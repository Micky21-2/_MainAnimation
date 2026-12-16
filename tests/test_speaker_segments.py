import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from speaker_segments import build_segment_plan


def timeline(duration, segments):
    return {
        "audio_file": "",
        "summary": {"audio_duration_seconds": duration},
        "segments": segments,
    }


class SpeakerSegmentTests(unittest.TestCase):
    def write_timeline(self, data):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "timeline.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def write_cutlist(self, data):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "cutlist.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_examples_use_actual_remainders_and_respect_20_second_limit(self):
        expected = {
            17: [17],
            20: [20],
            38: [20, 18],
            52: [20, 20, 12],
        }
        for duration, expected_durations in expected.items():
            with self.subTest(duration=duration):
                plan = build_segment_plan(duration)
                self.assertEqual(
                    [chunk["duration"] for chunk in plan],
                    expected_durations,
                )

    def test_speaker_boundaries_select_speaking_or_listening(self):
        path = self.write_timeline(
            timeline(
                40,
                [
                    {"start": 0, "end": 17, "speaker": "professor"},
                    {"start": 17, "end": 25, "speaker": "other"},
                    {"start": 25, "end": 40, "speaker": "professor"},
                ],
            )
        )
        plan = build_segment_plan(40, timeline_path=path)
        self.assertEqual(
            [(chunk["start"], chunk["end"], chunk["animation_mode"]) for chunk in plan],
            [(0.0, 17.0, "speaking"), (17.0, 25.0, "listening"), (25.0, 40.0, "speaking")],
        )

    def test_short_other_interval_uses_previous_professor_mode_once(self):
        path = self.write_timeline(
            timeline(
                18,
                [
                    {"start": 0, "end": 10, "speaker": "professor"},
                    {"start": 10, "end": 12, "speaker": "other"},
                    {"start": 12, "end": 18, "speaker": "professor"},
                ],
            )
        )
        plan = build_segment_plan(18, timeline_path=path)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["animation_mode"], "speaking")
        self.assertEqual(
            [item["speaker"] for item in plan[0]["speaker_intervals"]],
            ["professor", "other", "professor"],
        )
        self.assertEqual(
            plan[0]["speaker_intervals"][1]["short_interval_assignment"],
            "previous_professor",
        )

    def test_short_other_without_preceding_professor_remains_listening(self):
        path = self.write_timeline(
            timeline(
                7,
                [
                    {"start": 0, "end": 3, "speaker": "other"},
                    {"start": 3, "end": 7, "speaker": "professor"},
                ],
            )
        )
        plan = build_segment_plan(7, timeline_path=path)
        self.assertEqual(
            [chunk["animation_mode"] for chunk in plan],
            ["listening", "speaking"],
        )

    def test_brief_silence_inherits_previous_animation_mode(self):
        path = self.write_timeline(
            timeline(
                12,
                [
                    {"start": 0, "end": 5, "speaker": "professor"},
                    {
                        "start": 5,
                        "end": 5.2,
                        "speaker": "none",
                        "speech_detected": False,
                    },
                    {"start": 5.2, "end": 12, "speaker": "professor"},
                ],
            )
        )
        plan = build_segment_plan(12, timeline_path=path)
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["animation_mode"], "speaking")
        self.assertEqual(
            [item["speaker"] for item in plan[0]["speaker_intervals"]],
            ["professor", "none", "professor"],
        )

    def test_brief_silence_stays_with_professor_before_long_other_turn(self):
        path = self.write_timeline(
            timeline(
                16,
                [
                    {"start": 0, "end": 5, "speaker": "professor"},
                    {
                        "start": 5,
                        "end": 5.2,
                        "speaker": "none",
                        "speech_detected": False,
                    },
                    {"start": 5.2, "end": 16, "speaker": "other"},
                ],
            )
        )
        plan = build_segment_plan(16, timeline_path=path)
        self.assertEqual(
            [(chunk["animation_mode"], chunk["duration"]) for chunk in plan],
            [("speaking", 5.2), ("listening", 10.8)],
        )

    def test_cutlist_maps_original_intervals_to_processed_timestamps(self):
        timeline_path = self.write_timeline(
            timeline(
                20,
                [
                    {"start": 0, "end": 10, "speaker": "professor"},
                    {"start": 10, "end": 20, "speaker": "other"},
                ],
            )
        )
        cutlist_path = self.write_cutlist(
            {
                "original_duration_sec": 20,
                "processed_duration_sec": 10,
                "keep_segments": [
                    {"start": 0, "end": 5},
                    {"start": 15, "end": 20},
                ],
            }
        )
        plan = build_segment_plan(
            10,
            timeline_path=timeline_path,
            cutlist_path=cutlist_path,
        )
        self.assertEqual(
            [(chunk["start"], chunk["end"], chunk["animation_mode"]) for chunk in plan],
            [(0.0, 5.0, "speaking"), (5.0, 10.0, "listening")],
        )
        self.assertEqual(plan[1]["speaker_intervals"][0]["source_start"], 15)
        self.assertEqual(
            plan[1]["speaker_intervals"][0]["source_interval_duration"],
            10,
        )

    def test_short_other_after_removed_pause_uses_previous_professor(self):
        timeline_path = self.write_timeline(
            timeline(
                20,
                [
                    {"start": 0, "end": 3, "speaker": "professor"},
                    {
                        "start": 3,
                        "end": 13,
                        "speaker": "none",
                        "speech_detected": False,
                    },
                    {"start": 13, "end": 16, "speaker": "other"},
                    {"start": 16, "end": 20, "speaker": "professor"},
                ],
            )
        )
        cutlist_path = self.write_cutlist(
            {
                "original_duration_sec": 20,
                "processed_duration_sec": 10,
                "keep_segments": [
                    {"start": 0, "end": 3},
                    {"start": 13, "end": 20},
                ],
            }
        )
        plan = build_segment_plan(
            10,
            timeline_path=timeline_path,
            cutlist_path=cutlist_path,
        )
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0]["animation_mode"], "speaking")
        self.assertEqual(
            [interval["speaker"] for interval in plan[0]["speaker_intervals"]],
            ["professor", "other", "professor"],
        )

    def test_uncertain_after_professor_continues_speaking_mode(self):
        path = self.write_timeline(
            timeline(
                50,
                [
                    {"start": 0, "end": 20, "speaker": "professor"},
                    {
                        "start": 20,
                        "end": 40,
                        "speaker": "uncertain",
                        "speech_detected": True,
                        "similarity": 0.68,
                    },
                    {"start": 40, "end": 50, "speaker": "professor"},
                ],
            )
        )

        plan = build_segment_plan(50, timeline_path=path)

        self.assertEqual(
            [(chunk["start"], chunk["end"], chunk["animation_mode"]) for chunk in plan],
            [
                (0.0, 20.0, "speaking"),
                (20.0, 40.0, "speaking"),
                (40.0, 50.0, "speaking"),
            ],
        )
        self.assertAlmostEqual(plan[0]["start"], 0.0)
        self.assertAlmostEqual(plan[-1]["end"], 50.0)
        for previous, current in zip(plan, plan[1:]):
            self.assertAlmostEqual(previous["end"], current["start"])
        self.assertTrue(all(chunk["duration"] <= 20 for chunk in plan))

    def test_rejects_maximum_above_hard_limit(self):
        with self.assertRaisesRegex(ValueError, "at most 20"):
            build_segment_plan(30, max_segment_seconds=21)


if __name__ == "__main__":
    unittest.main()
