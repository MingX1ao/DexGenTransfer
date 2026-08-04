import tempfile
from pathlib import Path
import unittest

from anygrasp_sapien.rl.baseline import load_object_list, summarize_attempts


class BaselineReportTest(unittest.TestCase):
    def test_load_object_list_ignores_comments_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "objects.txt"
            path.write_text("# split\na\n\nb\n", encoding="utf-8")
            self.assertEqual(load_object_list(path), ("a", "b"))
            path.write_text("a\na\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_object_list(path)

    def test_summarizes_physical_and_process_failures(self):
        attempts = [
            _attempt("a", True, None, 0.1, True),
            _attempt("a", False, "lost_after_close", 0.0, False),
            {"status": "process_error", "object_code": "b", "seed": 0},
        ]
        metrics = summarize_attempts(attempts)
        self.assertEqual(metrics["completed_count"], 2)
        self.assertEqual(metrics["process_failure_count"], 1)
        self.assertEqual(metrics["success_rate"], 0.5)
        self.assertEqual(metrics["failure_counts"], {"lost_after_close": 1})
        self.assertEqual(metrics["per_object"]["a"]["attempt_count"], 2)


def _attempt(object_code, success, failure, final_height, grasp_after_close):
    return {
        "status": "completed",
        "object_code": object_code,
        "seed": 0,
        "summary": {
            "success": success,
            "failure": failure,
            "grasping_after_close": grasp_after_close,
            "initial_object_height": 0.0,
            "final_object_height": final_height,
            "max_object_height": final_height,
            "elapsed_s": 2.0,
        },
    }


if __name__ == "__main__":
    unittest.main()
