import os
import sys
import unittest


sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "codes"),
)

from tacc_evaluation import (  # noqa: E402
    evaluate_tacc_after_round,
    is_tacc_evaluation_round,
    resolve_tacc_evaluation_enabled,
    resolve_tacc_evaluation_rounds,
    tacc_evaluation_skip_reason,
)


class FakeServer:
    def __init__(self):
        self.evaluation_calls = 0

    def evaluate_ensemble(self):
        self.evaluation_calls += 1
        return {"test_accuracy": 0.75}


class TaccEvaluationTest(unittest.TestCase):
    def test_missing_switch_defaults_to_enabled(self):
        self.assertTrue(resolve_tacc_evaluation_enabled({}))

    def test_explicit_boolean_values_are_supported(self):
        self.assertTrue(resolve_tacc_evaluation_enabled({
            "evaluate_tacc_after_each_round": True,
        }))
        self.assertFalse(resolve_tacc_evaluation_enabled({
            "evaluate_tacc_after_each_round": False,
        }))

    def test_non_boolean_values_are_rejected(self):
        for invalid_value in ["false", 0, 1, None]:
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaisesRegex(ValueError, "JSON boolean"):
                    resolve_tacc_evaluation_enabled({
                        "evaluate_tacc_after_each_round": invalid_value,
                    })

    def test_enabled_evaluation_calls_server(self):
        server = FakeServer()
        result = evaluate_tacc_after_round(server, True)
        self.assertEqual(result, {"test_accuracy": 0.75})
        self.assertEqual(server.evaluation_calls, 1)

    def test_disabled_evaluation_does_not_call_server(self):
        server = FakeServer()
        result = evaluate_tacc_after_round(server, False)
        self.assertIsNone(result)
        self.assertEqual(server.evaluation_calls, 0)

    def test_missing_range_allows_every_round(self):
        schedule = resolve_tacc_evaluation_rounds({})
        self.assertIsNone(schedule)
        self.assertTrue(is_tacc_evaluation_round(schedule, 1))
        self.assertTrue(is_tacc_evaluation_round(schedule, 100))

    def test_closed_range_includes_both_endpoints(self):
        schedule = resolve_tacc_evaluation_rounds({
            "tacc_evaluation_rounds": "5-10",
        })
        self.assertEqual(schedule, "5-10")
        self.assertFalse(is_tacc_evaluation_round(schedule, 4))
        self.assertTrue(is_tacc_evaluation_round(schedule, 5))
        self.assertTrue(is_tacc_evaluation_round(schedule, 10))
        self.assertFalse(is_tacc_evaluation_round(schedule, 11))

    def test_single_round_range(self):
        schedule = resolve_tacc_evaluation_rounds({
            "tacc_evaluation_rounds": "3-3",
        })
        self.assertFalse(is_tacc_evaluation_round(schedule, 2))
        self.assertTrue(is_tacc_evaluation_round(schedule, 3))
        self.assertFalse(is_tacc_evaluation_round(schedule, 4))

    def test_outside_range_does_not_call_server(self):
        server = FakeServer()
        result = evaluate_tacc_after_round(
            server,
            True,
            "3-4",
            2,
        )
        self.assertIsNone(result)
        self.assertEqual(server.evaluation_calls, 0)
        self.assertEqual(
            tacc_evaluation_skip_reason(True, "3-4", 2),
            "round_outside_tacc_evaluation_rounds",
        )

    def test_inside_range_calls_server(self):
        server = FakeServer()
        result = evaluate_tacc_after_round(
            server,
            True,
            "3-4",
            3,
        )
        self.assertEqual(result, {"test_accuracy": 0.75})
        self.assertEqual(server.evaluation_calls, 1)

    def test_disabled_switch_overrides_matching_range(self):
        server = FakeServer()
        result = evaluate_tacc_after_round(
            server,
            False,
            "3-4",
            3,
        )
        self.assertIsNone(result)
        self.assertEqual(server.evaluation_calls, 0)
        self.assertEqual(
            tacc_evaluation_skip_reason(False, "3-4", 3),
            "evaluate_tacc_after_each_round_disabled",
        )

    def test_invalid_ranges_are_rejected(self):
        for invalid_value in ["third-fourth", "10-5", "0-1", 5, None]:
            with self.subTest(invalid_value=invalid_value):
                with self.assertRaises(ValueError):
                    resolve_tacc_evaluation_rounds({
                        "tacc_evaluation_rounds": invalid_value,
                    })


if __name__ == "__main__":
    unittest.main()
