"""Crop a fixed-width participant strip from the right of a reference video."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def find_binary(name: str) -> str:
    binary = shutil.which(name)
    if binary is None:
        raise RuntimeError(f"{name} must be available on PATH.")
    shim = Path(binary)
    package_binary = (
        shim.parent.parent / "lib" / "ffmpeg" / "tools" / "ffmpeg" / shim.name
    )
    return str(package_binary if package_binary.is_file() else shim)


def probe_video(path: Path, ffprobe: str) -> tuple[int, int]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    return int(streams[0]["width"]), int(streams[0]["height"])


def crop_reference_video(
    source: Path,
    output: Path,
    right_crop_px: int,
    ffmpeg: str | None = None,
    ffprobe: str | None = None,
) -> tuple[int, int]:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Reference video not found: {source}")
    if output == source:
        raise ValueError("Cropped reference output must not overwrite the source video.")
    if right_crop_px < 2 or right_crop_px % 2:
        raise ValueError("The right crop width must be a positive even number.")

    ffmpeg = ffmpeg or find_binary("ffmpeg")
    ffprobe = ffprobe or find_binary("ffprobe")
    width, height = probe_video(source, ffprobe)
    cropped_width = width - right_crop_px
    if cropped_width < 2 or cropped_width % 2:
        raise ValueError(
            f"Cropping {right_crop_px}px from a {width}px video must leave a "
            "positive even width."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"crop={cropped_width}:{height}:0:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
    print(
        f"Cropped {right_crop_px}px from the right: "
        f"{width}x{height} -> {cropped_width}x{height}"
    )
    return cropped_width, height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--right-px", required=True, type=int)
    args = parser.parse_args()
    crop_reference_video(args.input, args.output, args.right_px)


if __name__ == "__main__":
    main()
