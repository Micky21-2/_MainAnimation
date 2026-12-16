import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_slide_timeline import align_last_segment_to_video_end
from compose_lecture import load_composite_timeline
from vary_layout import vary_timeline


class TimelineAlignmentTests(unittest.TestCase):
    def test_slide_timeline_last_segment_reaches_video_end(self):
        segments = [
            {"start_sec": 0.0, "end_sec": 9.0, "duration_sec": 9.0},
            {"start_sec": 9.0, "end_sec": 19.0, "duration_sec": 10.0},
        ]

        align_last_segment_to_video_end(segments, 19.8)

        self.assertAlmostEqual(segments[-1]["end_sec"], 19.8)
        self.assertAlmostEqual(segments[-1]["duration_sec"], 10.8)

    def test_slide_timeline_rejects_uncovered_video_tail(self):
        segments = [
            {"start_sec": 0.0, "end_sec": 8.0, "duration_sec": 8.0},
        ]

        with self.assertRaisesRegex(ValueError, "does not reach"):
            align_last_segment_to_video_end(segments, 10.0)

    def test_compositor_aligns_small_final_boundary_rounding(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "timeline.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "type": "character",
                            "start": 0.0,
                            "duration": 9.5,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            timeline = load_composite_timeline(str(path), 10.0)

        self.assertAlmostEqual(timeline[-1]["duration"], 10.0)

    def test_compositor_rejects_large_timeline_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "timeline.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "type": "character",
                            "start": 0.0,
                            "duration": 8.0,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Timeline ends"):
                load_composite_timeline(str(path), 10.0)

    def test_varied_timeline_preserves_total_duration_and_continuity(self):
        timeline = [
            {
                "type": "slide",
                "image": "slide.png",
                "start": 0.0,
                "duration": 500.0,
            }
        ]

        varied = vary_timeline(timeline, side_flip_threshold=100.0)

        self.assertAlmostEqual(
            sum(entry["duration"] for entry in varied),
            500.0,
        )
        for previous, following in zip(varied, varied[1:]):
            self.assertAlmostEqual(
                previous["start"] + previous["duration"],
                following["start"],
            )


if __name__ == "__main__":
    unittest.main()
