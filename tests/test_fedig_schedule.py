import os
import sys
import unittest


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from fedig_schedule import (  # noqa: E402
    has_any_fedig_active_round,
    is_fedig_active_round,
    resolve_fedig_active_rounds,
    resolve_fedig_threshold_schedule,
    resolve_fedig_thresholds_for_round,
)


class FedigScheduleTest(unittest.TestCase):
    def test_inclusive_range_is_active_only_inside_both_endpoints(self):
        schedule = resolve_fedig_active_rounds({
            "fedig_active_rounds": "3-4",
        })
        self.assertEqual(schedule, "3-4")
        self.assertFalse(is_fedig_active_round(schedule, 2))
        self.assertTrue(is_fedig_active_round(schedule, 3))
        self.assertTrue(is_fedig_active_round(schedule, 4))
        self.assertFalse(is_fedig_active_round(schedule, 5))

    def test_larger_range_includes_first_and_last_round(self):
        schedule = resolve_fedig_active_rounds({
            "fedig_active_rounds": "5-10",
        })
        self.assertFalse(is_fedig_active_round(schedule, 4))
        self.assertTrue(is_fedig_active_round(schedule, 5))
        self.assertTrue(is_fedig_active_round(schedule, 10))
        self.assertFalse(is_fedig_active_round(schedule, 11))

    def test_legacy_integer_keeps_initial_round_semantics(self):
        schedule = resolve_fedig_active_rounds({
            "fedig_active_rounds": 5,
        })
        self.assertTrue(is_fedig_active_round(schedule, 1))
        self.assertTrue(is_fedig_active_round(schedule, 5))
        self.assertFalse(is_fedig_active_round(schedule, 6))

    def test_none_still_means_all_rounds(self):
        schedule = resolve_fedig_active_rounds({
            "fedig_active_rounds": None,
        })
        self.assertTrue(is_fedig_active_round(schedule, 1))
        self.assertTrue(is_fedig_active_round(schedule, 100))

    def test_range_spacing_is_normalized(self):
        schedule = resolve_fedig_active_rounds({
            "fedig_active_rounds": " 3 - 4 ",
        })
        self.assertEqual(schedule, "3-4")

    def test_invalid_or_reversed_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "start"):
            resolve_fedig_active_rounds({
                "fedig_active_rounds": "10-5",
            })
        with self.assertRaisesRegex(ValueError, "inclusive range"):
            resolve_fedig_active_rounds({
                "fedig_active_rounds": "third-fourth",
            })

    def test_zero_schedule_does_not_create_synthesizer(self):
        self.assertFalse(has_any_fedig_active_round(0))
        self.assertFalse(has_any_fedig_active_round("0-0"))
        self.assertTrue(has_any_fedig_active_round("3-4"))

    def test_canonical_configuration_is_supported(self):
        self.assertEqual(
            resolve_fedig_active_rounds({
                "fedig_active_rounds": "5-10",
            }),
            "5-10",
        )

    def test_threshold_schedule_uses_closed_ranges_and_defaults(self):
        schedule = resolve_fedig_threshold_schedule({
            "fedig_threshold_schedule": {
                "3-4": {
                    "bilevel_stop_threshold": 0,
                    "detection_threshold": 1,
                },
                "5-10": {
                    "bilevel_stop_threshold": 0.2,
                    "detection_threshold": 0.3,
                },
            },
        })

        for round_number, expected in [
            (2, (0.6, 0.7, None)),
            (3, (0.0, 1.0, "3-4")),
            (4, (0.0, 1.0, "3-4")),
            (5, (0.2, 0.3, "5-10")),
            (10, (0.2, 0.3, "5-10")),
            (11, (0.6, 0.7, None)),
        ]:
            resolved = resolve_fedig_thresholds_for_round(
                schedule,
                round_number,
                0.6,
                0.7,
            )
            self.assertEqual(
                (
                    resolved["bilevel_stop_threshold"],
                    resolved["detection_threshold"],
                    resolved["matched_range"],
                ),
                expected,
            )

    def test_single_round_threshold_range(self):
        schedule = resolve_fedig_threshold_schedule({
            "fedig_threshold_schedule": {
                "3-3": {
                    "bilevel_stop_threshold": 0,
                    "detection_threshold": 1,
                },
            },
        })
        self.assertIsNone(resolve_fedig_thresholds_for_round(
            schedule, 2, 0.4, 0.5
        )["matched_range"])
        self.assertEqual(resolve_fedig_thresholds_for_round(
            schedule, 3, 0.4, 0.5
        )["matched_range"], "3-3")
        self.assertIsNone(resolve_fedig_thresholds_for_round(
            schedule, 4, 0.4, 0.5
        )["matched_range"])

    def test_missing_threshold_schedule_preserves_defaults(self):
        schedule = resolve_fedig_threshold_schedule({})
        resolved = resolve_fedig_thresholds_for_round(
            schedule, 8, 0.25, 0.75
        )
        self.assertEqual(resolved, {
            "bilevel_stop_threshold": 0.25,
            "detection_threshold": 0.75,
            "matched_range": None,
        })

    def test_overlapping_threshold_ranges_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            resolve_fedig_threshold_schedule({
                "fedig_threshold_schedule": {
                    "3-5": {
                        "bilevel_stop_threshold": 0,
                        "detection_threshold": 1,
                    },
                    "5-10": {
                        "bilevel_stop_threshold": 0.2,
                        "detection_threshold": 0.3,
                    },
                },
            })

    def test_invalid_threshold_schedule_is_rejected(self):
        valid_settings = {
            "bilevel_stop_threshold": 0,
            "detection_threshold": 1,
        }
        for bad_range in ["third-fourth", "10-5", "0-1"]:
            with self.subTest(bad_range=bad_range):
                with self.assertRaises(ValueError):
                    resolve_fedig_threshold_schedule({
                        "fedig_threshold_schedule": {
                            bad_range: valid_settings,
                        },
                    })

        for bad_value in ["not-a-number", float("nan"), float("inf")]:
            with self.subTest(bad_value=bad_value):
                with self.assertRaisesRegex(ValueError, "finite number"):
                    resolve_fedig_threshold_schedule({
                        "fedig_threshold_schedule": {
                            "3-4": {
                                "bilevel_stop_threshold": bad_value,
                                "detection_threshold": 1,
                            },
                        },
                    })


if __name__ == "__main__":
    unittest.main()
