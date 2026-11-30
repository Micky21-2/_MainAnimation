"""Align generated animation clips to their planned timeline durations."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def allocate_frame_counts(
    segments: list[dict[str, Any]], fps: int
) -> list[int]:
    if fps <= 0:
        raise ValueError("fps must be greater than zero")
    if not segments:
        raise ValueError("The segment plan is empty.")

    frame_counts: list[int] = []
    previous_end = 0.0
    for index, segment in enumerate(segments):
        start = float(segment["start"])
        end = float(segment["end"])
        duration = float(segment["duration"])
        if not all(math.isfinite(value) for value in (start, end, duration)):
            raise ValueError(f"Segment {index} contains a non-finite timestamp.")
        if start < 0 or end <= start or duration <= 0:
            raise ValueError(f"Segment {index} has an invalid time interval.")
        if abs(start - previous_end) > 1e-4:
            raise ValueError(
                f"Segment plan has a gap or overlap at segment {index}: "
                f"expected {previous_end:.6f}s, got {start:.6f}s."
            )
        if abs((end - start) - duration) > 1e-3:
            raise ValueError(f"Segment {index} duration does not match its interval.")

        start_frame = math.floor(start * fps + 0.5)
        end_frame = math.floor(end * fps + 0.5)
        frame_count = end_frame - start_frame
        if frame_count < 1:
            raise ValueError(f"Segment {index} is shorter than one output frame.")
        frame_counts.append(frame_count)
        previous_end = end

    return frame_counts


def probe_video(path: Path, ffprobe: str) -> tuple[int, float]:
    result = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    info = json.loads(result.stdout)
    streams = info.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    stream = streams[0]
    frames = int(stream.get("nb_read_frames", "0"))
    duration = float(
        stream.get("duration") or info.get("format", {}).get("duration", 0)
    )
    if frames <= 0 or duration <= 0:
        raise ValueError(f"Could not determine frame count and duration for {path}")
    return frames, duration


def align_animation_segments(
    segments: list[dict[str, Any]],
    segments_dir: Path | str,
    output: Path | str,
    fps: int = 24,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> tuple[int, float]:
    frame_counts = allocate_frame_counts(segments, fps)
    segments_dir = Path(segments_dir).resolve()
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    total_frames = sum(frame_counts)
    target_duration = total_frames / fps
    with tempfile.TemporaryDirectory(
        prefix=f".{output.stem}_align_",
        dir=output.parent,
    ) as temporary:
        temporary_dir = Path(temporary)
        aligned_dir = temporary_dir / "segments"
        aligned_dir.mkdir()
        concat_file = temporary_dir / "concat.txt"
        partial_output = temporary_dir / output.name
        aligned_paths: list[Path] = []

        print(
            f"Aligning {len(segments)} segments to {total_frames} frames "
            f"({target_duration:.3f}s at {fps} fps)."
        )
        for index, target_frames in enumerate(frame_counts):
            segment = segments[index]
            segment_index = int(segment.get("index", index))
            source = segments_dir / f"segment_{segment_index:04d}.mp4"
            if not source.is_file():
                raise FileNotFoundError(f"Animation segment not found: {source}")

            source_frames, _ = probe_video(source, ffprobe)
            padding_frames = max(0, target_frames - source_frames)
            aligned = aligned_dir / f"segment_{index:04d}.mp4"
            filter_graph = (
                f"tpad=stop_mode=clone:stop={padding_frames},"
                f"trim=end_frame={target_frames},"
                f"setpts=N/({fps}*TB)"
            )
            _run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-an",
                    "-vf",
                    filter_graph,
                    "-r",
                    str(fps),
                    "-fps_mode",
                    "cfr",
                    "-frames:v",
                    str(target_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "2",
                    str(aligned),
                ]
            )
            aligned_frames, _ = probe_video(aligned, ffprobe)
            if aligned_frames != target_frames:
                raise RuntimeError(
                    f"Aligned segment {segment_index} has {aligned_frames} frames; "
                    f"expected {target_frames}."
                )
            aligned_paths.append(aligned)
            if (index + 1) % 25 == 0 or index + 1 == len(segments):
                print(f"  Aligned {index + 1}/{len(segments)} segments")

        with concat_file.open("w", encoding="utf-8", newline="\n") as file:
            for path in aligned_paths:
                escaped = path.resolve().as_posix().replace("'", r"'\''")
                file.write(f"file '{escaped}'\n")

        _run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(partial_output),
            ]
        )
        output_frames, output_duration = probe_video(partial_output, ffprobe)
        if output_frames != total_frames:
            raise RuntimeError(
                f"Aligned animation has {output_frames} frames; expected {total_frames}."
            )
        if abs(output_duration - target_duration) > 1 / fps:
            raise RuntimeError(
                f"Aligned animation duration is {output_duration:.6f}s; "
                f"expected {target_duration:.6f}s."
            )

        os.replace(partial_output, output)

    print(f"Aligned animation: {output} ({output_duration:.3f}s)")
    return total_frames, output_duration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment-plan", required=True, type=Path)
    parser.add_argument("--segments-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()

    plan = json.loads(args.segment_plan.read_text(encoding="utf-8"))
    segments = plan.get("segments")
    if not isinstance(segments, list):
        raise ValueError(f"No segment list found in {args.segment_plan}")

    align_animation_segments(
        segments=segments,
        segments_dir=args.segments_dir,
        output=args.output,
        fps=args.fps,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
    )


if __name__ == "__main__":
    main()
