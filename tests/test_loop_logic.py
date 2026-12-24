import unittest

from loop_logic import collect, initial_state, route_after_review


class RouteTest(unittest.TestCase):
    def test_pass_stops(self):
        self.assertEqual(route_after_review({"decision": "PASS", "revision_count": 0}, 2), "done")

    def test_revise_loops_until_limit(self):
        self.assertEqual(route_after_review({"decision": "REVISE", "revision_count": 1}, 2), "revise")
        self.assertEqual(route_after_review({"decision": "REVISE", "revision_count": 2}, 2), "done")

    def test_zero_limit_never_revises(self):
        self.assertEqual(route_after_review({"decision": "REVISE", "revision_count": 0}, 0), "done")


class CollectTest(unittest.TestCase):
    def test_folds_stream_into_result(self):
        stream = [
            {"writer": {"draft": "v1", "feedback": "", "decision": "", "revision_count": 0}},
            {"reviewer": {"decision": "REVISE", "feedback": "add an example"}},
            {"reviser": {"draft": "v2", "revision_count": 1}},
            {"reviewer": {"decision": "PASS", "feedback": ""}},
        ]
        result = collect(stream, "What is RAG?")
        self.assertEqual(result["final_answer"], "v2")
        self.assertEqual(result["final_decision"], "PASS")
        self.assertEqual(result["revision_count"], 1)
        self.assertFalse(result["stopped_by_limit"])
        self.assertEqual([e["agent"] for e in result["events"]], ["writer", "reviewer", "reviser", "reviewer"])
        self.assertEqual(result["events"][2]["revision_count"], 1)

    def test_flags_limit(self):
        stream = [
            {"writer": {"draft": "v1", "revision_count": 0}},
            {"reviewer": {"decision": "REVISE", "feedback": "x"}},
            {"reviser": {"draft": "v2", "revision_count": 1}},
            {"reviewer": {"decision": "REVISE", "feedback": "y"}},
        ]
        self.assertTrue(collect(stream, "t")["stopped_by_limit"])

    def test_initial_state(self):
        self.assertEqual(initial_state("t")["revision_count"], 0)


if __name__ == "__main__":
    unittest.main()
