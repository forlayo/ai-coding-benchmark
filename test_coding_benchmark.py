import json
import tempfile
import unittest
from pathlib import Path

import coding_benchmark as bench


class CodingBenchmarkTests(unittest.TestCase):
    def test_extracts_python_fenced_block(self):
        text = "Here is the answer:\n```python\n\ndef solve(x):\n    return x + 1\n```\n"
        self.assertEqual(bench.extract_code(text).strip(), "def solve(x):\n    return x + 1")

    def test_summarizes_throughput_from_usage_tokens(self):
        samples = [
            {"ok": True, "latency_s": 2.0, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}},
            {"ok": True, "latency_s": 1.0, "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}},
            {"ok": False, "latency_s": 0.5, "usage": {}},
        ]
        summary = bench.summarize_throughput(samples, wall_s=3.0)
        self.assertEqual(summary["requests_ok"], 2)
        self.assertEqual(summary["requests_failed"], 1)
        self.assertEqual(summary["completion_tokens"], 30)
        self.assertAlmostEqual(summary["completion_tokens_per_s"], 10.0)

    def test_grades_candidate_code_with_unit_tests(self):
        task = bench.CodingTask(
            task_id="add_one",
            title="Add one",
            prompt="Write add_one.",
            entrypoint="add_one",
            tests=["assert add_one(1) == 2", "assert add_one(-1) == 0"],
        )
        tmp = Path(".tmp-bench-test")
        tmp.mkdir(exist_ok=True)
        result = bench.run_python_task_tests(
            task,
            "def add_one(x):\n    return x + 1\n",
            tmp,
            timeout_s=3,
        )
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()



