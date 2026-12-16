import importlib.util
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "process_audio",
    ROOT / "scripts" / "00_process_audio.py",
)
process_audio = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(process_audio)


class AudioVideoAlignmentTests(unittest.TestCase):
    def test_video_cutlist_uses_offset_from_narration_timeline(self):
        segments = [(0.0, 2.0), (5.0, 8.0)]

        video_segments = process_audio.build_video_keep_segments(
            segments,
            video_offset=3.0,
            video_duration=11.0,
        )

        self.assertEqual(video_segments, [(3.0, 5.0), (8.0, 11.0)])

    def test_rejects_video_that_cannot_cover_the_kept_audio(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            process_audio.build_video_keep_segments(
                [(0.0, 8.0)],
                video_offset=3.0,
                video_duration=10.0,
            )

    def test_rejects_invalid_offset(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            process_audio.build_video_keep_segments(
                [(0.0, 2.0)],
                video_offset=-1.0,
                video_duration=10.0,
            )


if __name__ == "__main__":
    unittest.main()
