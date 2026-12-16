import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from align_animation import align_animation_segments, allocate_frame_counts


class AnimationAlignmentTests(unittest.TestCase):
    def test_frame_counts_follow_absolute_boundaries_without_accumulating_rounding(self):
        segments = [
            {"index": 0, "start": 0.0, "end": 0.127, "duration": 0.127},
            {"index": 1, "start": 0.127, "end": 1.064, "duration": 0.937},
            {"index": 2, "start": 1.064, "end": 2.003, "duration": 0.939},
        ]

        counts = allocate_frame_counts(segments, 24)

        self.assertEqual(counts, [3, 23, 22])
        self.assertEqual(sum(counts), round(2.003 * 24))

    def test_rejects_gaps_and_overlaps(self):
        segments = [
            {"start": 0.0, "end": 1.0, "duration": 1.0},
            {"start": 1.1, "end": 2.0, "duration": 0.9},
        ]

        with self.assertRaisesRegex(ValueError, "gap or overlap"):
            allocate_frame_counts(segments, 24)

    def test_alignment_accepts_string_paths(self):
        segments = [{"start": 0.0, "end": 1.0, "duration": 1.0}]

        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(FileNotFoundError, "Animation segment not found"):
                align_animation_segments(
                    segments=segments,
                    segments_dir=temporary,
                    output=str(Path(temporary) / "aligned.mp4"),
                )
