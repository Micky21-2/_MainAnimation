"""Build timestamp-preserving animation segments from speaker timelines."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


MAX_SEGMENT_SECONDS = 25.0
SHORT_INTERVAL_SECONDS = 5.0
SHORT_SILENCE_BRIDGE_SECONDS = 0.5
MIN_GENERATION_SEGMENT_SECONDS = 1.0
TIMELINE_EPSILON = 0.001


def _read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _finite_number(value: Any, description: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be a number.") from error
    if not math.isfinite(number):
        raise ValueError(f"{description} must be finite.")
    return number


def _audio_files_match(first: str, second: str) -> bool:
    first_path = Path(first)
    second_path = Path(second)
    if not first_path.exists() or not second_path.exists():
        return True
    if os.path.normcase(str(first_path.resolve())) == os.path.normcase(
        str(second_path.resolve())
    ):
        return True

    def digest(path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()

    return digest(first_path) == digest(second_path)


def _validate_audio_identity(
    timeline: dict[str, Any],
    cutlist: dict[str, Any] | None,
    source_audio_path: str | None,
) -> None:
    timeline_audio = timeline.get("audio_file")
    source_paths = [str(timeline_audio)] if timeline_audio else []
    if cutlist and cutlist.get("source_audio"):
        source_paths.append(str(cutlist["source_audio"]))
    if source_audio_path:
        source_paths.append(str(source_audio_path))
    if len(source_paths) < 2:
        return
    for first, second in zip(source_paths, source_paths[1:]):
        if not _audio_files_match(first, second):
            raise ValueError(
                "The speaker timeline, source audio, and pause-removal cutlist "
                "do not all refer to the same recording."
            )


def _normalize_timeline(
    timeline: dict[str, Any],
) -> tuple[float, list[dict[str, Any]]]:
    summary = timeline.get("summary", {})
    duration = _finite_number(
        summary.get("audio_duration_seconds"),
        "Timeline audio duration",
    )
    if duration <= 0:
        raise ValueError("Timeline audio duration must be greater than zero.")

    raw_segments = timeline.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("Speaker timeline must contain a 'segments' array.")

    allowed_speakers = {"professor", "other", "uncertain", "none"}
    normalized: list[dict[str, Any]] = []
    cursor = 0.0

    for raw in raw_segments:
        if not isinstance(raw, dict):
            raise ValueError("Every speaker timeline segment must be an object.")
        start = _finite_number(raw.get("start"), "Segment start")
        end = _finite_number(raw.get("end"), "Segment end")
        speaker = raw.get("speaker")
        if speaker not in allowed_speakers:
            raise ValueError(f"Unsupported speaker label: {speaker!r}.")
        if start < -TIMELINE_EPSILON or end <= start:
            raise ValueError(f"Invalid speaker interval: {start} to {end}.")
        if start < cursor - TIMELINE_EPSILON:
            raise ValueError(f"Overlapping speaker intervals near {start:.3f}s.")
        if start > duration + TIMELINE_EPSILON or end > duration + TIMELINE_EPSILON:
            raise ValueError(
                f"Speaker interval exceeds timeline duration: {start} to {end}."
            )
        if start > cursor + TIMELINE_EPSILON:
            normalized.append(
                {
                    "start": cursor,
                    "end": start,
                    "speaker": "none",
                    "similarity": None,
                    "speech_detected": False,
                }
            )
        else:
            start = cursor
        end = min(end, duration)
        if end <= start:
            continue
        normalized.append(
            {
                "start": start,
                "end": end,
                "speaker": speaker,
                "similarity": raw.get("similarity"),
                "speech_detected": bool(raw.get("speech_detected", speaker != "none")),
            }
        )
        cursor = end

    if cursor < duration - TIMELINE_EPSILON:
        normalized.append(
            {
                "start": cursor,
                "end": duration,
                "speaker": "none",
                "similarity": None,
                "speech_detected": False,
            }
        )
    elif normalized and normalized[-1]["end"] < duration:
        normalized[-1]["end"] = duration

    if not normalized:
        normalized.append(
            {
                "start": 0.0,
                "end": duration,
                "speaker": "none",
                "similarity": None,
                "speech_detected": False,
            }
        )

    for segment in normalized:
        segment["animation_mode"] = (
            "speaking" if segment["speaker"] == "professor" else "listening"
        )
    return duration, normalized


def _assign_short_intervals_to_previous_professor(
    segments: list[dict[str, Any]],
    short_interval_seconds: float,
) -> None:
    original_speakers = [segment["speaker"] for segment in segments]

    # Ambiguous speech should inherit an adjacent professor run when there is
    # no clear "other" speaker. This avoids turning a continuous professor
    # utterance into an unnecessary listening chunk.
    for index, segment in enumerate(segments):
        if segment["speaker"] != "uncertain":
            continue
        previous_speaker = None
        for previous_index in range(index - 1, -1, -1):
            if segments[previous_index]["speaker"] != "none":
                previous_speaker = segments[previous_index]["speaker"]
                break
        next_speaker = None
        for next_index in range(index + 1, len(segments)):
            if segments[next_index]["speaker"] != "none":
                next_speaker = segments[next_index]["speaker"]
                break
        if previous_speaker == "professor" or next_speaker == "professor":
            segment["animation_mode"] = "speaking"
            segment["uncertain_assignment"] = "adjacent_professor"

    index = 0
    while index < len(segments):
        if original_speakers[index] != "none":
            index += 1
            continue
        run_end = index + 1
        while run_end < len(segments) and original_speakers[run_end] == "none":
            run_end += 1
        silence_duration = segments[run_end - 1]["end"] - segments[index]["start"]
        if silence_duration <= SHORT_SILENCE_BRIDGE_SECONDS:
            if index > 0 and segments[index - 1]["animation_mode"] == "speaking":
                animation_mode = "speaking"
            else:
                next_speaker = next(
                    (
                        speaker
                        for speaker in original_speakers[run_end:]
                        if speaker != "none"
                    ),
                    None,
                )
                if next_speaker is not None:
                    animation_mode = (
                        "speaking" if next_speaker == "professor" else "listening"
                    )
                elif index > 0:
                    animation_mode = segments[index - 1]["animation_mode"]
                else:
                    animation_mode = "listening"
            for silence_index in range(index, run_end):
                segments[silence_index]["animation_mode"] = animation_mode
        index = run_end

    for index, segment in enumerate(segments):
        if (
            original_speakers[index] not in {"other", "uncertain"}
            or not segment["speech_detected"]
            or segment.get("source_interval_duration", segment["end"] - segment["start"])
            > short_interval_seconds
        ):
            continue

        previous_index = index - 1
        silence_duration = 0.0
        while (
            previous_index >= 0
            and original_speakers[previous_index] == "none"
            and silence_duration
            + segments[previous_index]["end"]
            - segments[previous_index]["start"]
            <= SHORT_SILENCE_BRIDGE_SECONDS
        ):
            silence_duration += (
                segments[previous_index]["end"]
                - segments[previous_index]["start"]
            )
            previous_index -= 1

        if previous_index < 0 or segments[previous_index]["animation_mode"] != "speaking":
            continue

        segment["animation_mode"] = "speaking"
        segment["short_interval_assignment"] = (
            "previous_professor"
            if original_speakers[previous_index] == "professor"
            else "previous_professor_run"
        )
        for silence_index in range(previous_index + 1, index):
            segments[silence_index]["animation_mode"] = "speaking"


def _load_cutlist(
    cutlist_path: str | os.PathLike[str],
    source_duration: float,
    audio_duration: float,
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    cutlist = _read_json(cutlist_path)
    original_duration = _finite_number(
        cutlist.get("original_duration_sec"),
        "Cutlist source duration",
    )
    processed_duration = _finite_number(
        cutlist.get("processed_duration_sec"),
        "Cutlist processed duration",
    )
    if abs(original_duration - source_duration) > 1.0:
        raise ValueError(
            "Cutlist source duration does not match the speaker timeline "
            f"({original_duration:.3f}s vs {source_duration:.3f}s)."
        )
    if abs(processed_duration - audio_duration) > 1.0:
        raise ValueError(
            "Cutlist processed duration does not match the animation audio "
            f"({processed_duration:.3f}s vs {audio_duration:.3f}s)."
        )

    raw_keep_segments = cutlist.get("keep_segments")
    if not isinstance(raw_keep_segments, list) or not raw_keep_segments:
        raise ValueError("Cutlist must contain a non-empty 'keep_segments' array.")

    keep_segments: list[tuple[float, float]] = []
    previous_end = 0.0
    for raw in raw_keep_segments:
        if not isinstance(raw, dict):
            raise ValueError("Every cutlist keep segment must be an object.")
        start = _finite_number(raw.get("start"), "Cutlist segment start")
        end = _finite_number(raw.get("end"), "Cutlist segment end")
        if (
            start < previous_end - TIMELINE_EPSILON
            or start < 0
            or end <= start
            or end > source_duration + TIMELINE_EPSILON
        ):
            raise ValueError(f"Invalid cutlist interval: {start} to {end}.")
        keep_segments.append((start, min(end, source_duration)))
        previous_end = end

    kept_duration = sum(end - start for start, end in keep_segments)
    if abs(kept_duration - processed_duration) > 1.0:
        raise ValueError(
            "Cutlist keep intervals do not add up to its processed duration."
        )
    return keep_segments, cutlist


def _map_to_processed_timeline(
    segments: list[dict[str, Any]],
    keep_segments: list[tuple[float, float]],
    audio_duration: float,
) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    processed_cursor = 0.0
    source_index = 0

    for keep_start, keep_end in keep_segments:
        while (
            source_index < len(segments)
            and segments[source_index]["end"] <= keep_start
        ):
            source_index += 1
        index = source_index
        while index < len(segments) and segments[index]["start"] < keep_end:
            source_segment = segments[index]
            overlap_start = max(keep_start, source_segment["start"])
            overlap_end = min(keep_end, source_segment["end"])
            mapped_start = processed_cursor + overlap_start - keep_start
            mapped_end = processed_cursor + overlap_end - keep_start
            mapped_end = min(mapped_end, audio_duration)
            if mapped_end > mapped_start + 1e-9:
                mapped.append(
                    {
                        "start": mapped_start,
                        "end": mapped_end,
                        "source_start": overlap_start,
                        "source_end": overlap_end,
                        "source_interval_duration": (
                            source_segment["end"] - source_segment["start"]
                        ),
                        "speaker": source_segment["speaker"],
                        "similarity": source_segment["similarity"],
                        "speech_detected": source_segment["speech_detected"],
                        "animation_mode": source_segment["animation_mode"],
                        "short_interval_assignment": source_segment.get(
                            "short_interval_assignment"
                        ),
                    }
                )
            index += 1
        processed_cursor += keep_end - keep_start

    if processed_cursor < audio_duration - TIMELINE_EPSILON:
        mapped.append(
            {
                "start": processed_cursor,
                "end": audio_duration,
                "source_start": None,
                "source_end": None,
                "source_interval_duration": None,
                "speaker": "none",
                "similarity": None,
                "speech_detected": False,
                "animation_mode": "listening",
            }
        )
    return mapped


def _clip_interval(interval: dict[str, Any], start: float, end: float) -> dict[str, Any]:
    clipped = dict(interval)
    clipped_start = max(start, interval["start"])
    clipped_end = min(end, interval["end"])
    source_start = interval.get("source_start")
    source_end = interval.get("source_end")
    if source_start is not None and source_end is not None:
        clipped["source_start"] = source_start + clipped_start - interval["start"]
        clipped["source_end"] = source_end - (interval["end"] - clipped_end)
    clipped["start"] = clipped_start
    clipped["end"] = clipped_end
    return clipped


def _chunks_from_timeline(
    mapped: list[dict[str, Any]],
    audio_duration: float,
    max_segment_seconds: float,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for interval in mapped:
        if (
            runs
            and runs[-1]["animation_mode"] == interval["animation_mode"]
            and abs(runs[-1]["end"] - interval["start"]) <= TIMELINE_EPSILON
        ):
            runs[-1]["end"] = interval["end"]
            runs[-1]["intervals"].append(interval)
        else:
            runs.append(
                {
                    "start": interval["start"],
                    "end": interval["end"],
                    "animation_mode": interval["animation_mode"],
                    "intervals": [interval],
                }
            )

    chunks: list[dict[str, Any]] = []
    for run in runs:
        start = run["start"]
        run_duration = run["end"] - run["start"]
        chunk_count = math.ceil(run_duration / max_segment_seconds)
        chunk_durations = [max_segment_seconds] * max(0, chunk_count - 1)
        chunk_durations.append(run_duration - sum(chunk_durations))
        if (
            len(chunk_durations) > 1
            and chunk_durations[-1] < MIN_GENERATION_SEGMENT_SECONDS
        ):
            shift = MIN_GENERATION_SEGMENT_SECONDS - chunk_durations[-1]
            chunk_durations[-2] -= shift
            chunk_durations[-1] += shift

        for chunk_duration in chunk_durations:
            end = min(start + chunk_duration, run["end"])
            speaker_intervals = [
                _clip_interval(interval, start, end)
                for interval in run["intervals"]
                if interval["end"] > start and interval["start"] < end
            ]
            speakers = {interval["speaker"] for interval in speaker_intervals}
            chunks.append(
                {
                    "index": len(chunks),
                    "start": start,
                    "end": end,
                    "duration": end - start,
                    "animation_mode": run["animation_mode"],
                    "speaker": next(iter(speakers)) if len(speakers) == 1 else "mixed",
                    "speaker_intervals": speaker_intervals,
                }
            )
            start = end

    if chunks:
        final_chunk = chunks[-1]
        end_delta = audio_duration - final_chunk["end"]
        if abs(end_delta) <= TIMELINE_EPSILON:
            previous_end = final_chunk["end"]
            final_chunk["end"] = audio_duration
            final_chunk["duration"] = audio_duration - final_chunk["start"]
            if final_chunk["speaker_intervals"]:
                final_interval = final_chunk["speaker_intervals"][-1]
                if abs(final_interval["end"] - previous_end) <= TIMELINE_EPSILON:
                    final_interval["end"] = audio_duration

    _validate_plan(chunks, audio_duration, max_segment_seconds)
    return chunks


def _chunks_without_timeline(
    audio_duration: float,
    max_segment_seconds: float,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    start = 0.0
    while start < audio_duration:
        end = min(start + max_segment_seconds, audio_duration)
        chunks.append(
            {
                "index": len(chunks),
                "start": start,
                "end": end,
                "duration": end - start,
                "animation_mode": "speaking",
                "speaker": "unverified",
                "speaker_intervals": [],
            }
        )
        start = end
    _validate_plan(chunks, audio_duration, max_segment_seconds)
    return chunks


def _validate_plan(
    chunks: list[dict[str, Any]],
    audio_duration: float,
    max_segment_seconds: float,
) -> None:
    if not chunks:
        raise ValueError("Audio segmentation produced no segments.")
    cursor = 0.0
    for chunk in chunks:
        if chunk["start"] < cursor - TIMELINE_EPSILON:
            raise ValueError("Audio segment plan contains overlapping chunks.")
        if abs(chunk["start"] - cursor) > TIMELINE_EPSILON:
            raise ValueError("Audio segment plan contains a gap.")
        if chunk["duration"] <= 0 or chunk["duration"] > max_segment_seconds + 1e-9:
            raise ValueError(
                f"Segment {chunk['index']} has invalid duration "
                f"{chunk['duration']:.6f}s."
            )
        cursor = chunk["end"]
    if abs(cursor - audio_duration) > TIMELINE_EPSILON:
        raise ValueError(
            f"Audio segment plan covers {cursor:.6f}s, expected {audio_duration:.6f}s."
        )


def build_segment_plan(
    audio_duration: float,
    max_segment_seconds: float = MAX_SEGMENT_SECONDS,
    timeline_path: str | os.PathLike[str] | None = None,
    cutlist_path: str | os.PathLike[str] | None = None,
    source_audio_path: str | None = None,
    short_interval_seconds: float = SHORT_INTERVAL_SECONDS,
) -> list[dict[str, Any]]:
    """Create adaptive, complete segment metadata without decoding audio."""
    audio_duration = _finite_number(audio_duration, "Animation audio duration")
    max_segment_seconds = _finite_number(max_segment_seconds, "Maximum segment duration")
    short_interval_seconds = _finite_number(
        short_interval_seconds,
        "Short interval duration",
    )
    if audio_duration <= 0:
        raise ValueError("Animation audio duration must be greater than zero.")
    if not 0 < max_segment_seconds <= MAX_SEGMENT_SECONDS:
        raise ValueError(
            f"Maximum segment duration must be greater than zero and at most "
            f"{MAX_SEGMENT_SECONDS:g} seconds."
        )
    if short_interval_seconds < 0:
        raise ValueError("Short interval duration cannot be negative.")
    if cutlist_path and not timeline_path:
        raise ValueError("A pause-removal cutlist requires a speaker timeline.")
    if not timeline_path:
        return _chunks_without_timeline(audio_duration, max_segment_seconds)

    timeline = _read_json(timeline_path)
    source_duration, segments = _normalize_timeline(timeline)
    cutlist = _read_json(cutlist_path) if cutlist_path else None
    _validate_audio_identity(timeline, cutlist, source_audio_path)

    if cutlist_path:
        keep_segments, _ = _load_cutlist(cutlist_path, source_duration, audio_duration)
    else:
        if abs(source_duration - audio_duration) > 1.0:
            raise ValueError(
                "Speaker timeline duration does not match the animation audio "
                f"({source_duration:.3f}s vs {audio_duration:.3f}s)."
            )
        keep_segments = [(0.0, min(source_duration, audio_duration))]
    mapped = _map_to_processed_timeline(segments, keep_segments, audio_duration)
    _assign_short_intervals_to_previous_professor(
        mapped,
        short_interval_seconds,
    )
    return _chunks_from_timeline(mapped, audio_duration, max_segment_seconds)
