#!/usr/bin/env python3
"""Deterministic throughput and coding-accuracy benchmark for OpenAI-compatible LLMs."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class CodingTask:
    task_id: str
    title: str
    prompt: str
    entrypoint: str
    tests: list[str]


THROUGHPUT_PROMPTS = [
    "Write a Python function that validates and normalizes a list of email addresses. Explain edge cases briefly.",
    "Given a REST API endpoint that times out intermittently, propose a concise retry strategy with Python code.",
    "Implement a TypeScript utility that deep-merges configuration objects without mutating inputs.",
    "Review this SQL query for performance problems and rewrite it with indexes in mind: SELECT * FROM events WHERE user_id = ? ORDER BY created_at DESC LIMIT 20.",
    "Create a small Python parser for comma-separated key=value pairs, including escaped commas.",
    "Explain how you would design idempotency for a payment webhook handler and include pseudocode.",
    "Write a pytest test suite for a function that chunks an iterable into fixed-size batches.",
    "Refactor a function that mixes validation, persistence, and notification into clearer units.",
]


CODING_TASKS = [
    CodingTask(
        task_id="balanced_brackets",
        title="Balanced brackets",
        entrypoint="is_balanced",
        prompt=(
            "Implement `is_balanced(s: str) -> bool`. It must return True when (), [], and {} "
            "are balanced and properly nested. Ignore all other characters."
        ),
        tests=[
            "assert is_balanced('') is True",
            "assert is_balanced('([]){}') is True",
            "assert is_balanced('([)]') is False",
            "assert is_balanced('a{b[c](d)e}f') is True",
            "assert is_balanced('(((()') is False",
        ],
    ),
    CodingTask(
        task_id="merge_intervals",
        title="Merge intervals",
        entrypoint="merge_intervals",
        prompt=(
            "Implement `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`. "
            "Intervals are inclusive. Return merged intervals sorted by start. Do not mutate the input."
        ),
        tests=[
            "data = [(5, 7), (1, 3), (2, 4), (10, 10)]\nassert merge_intervals(data) == [(1, 4), (5, 7), (10, 10)]\nassert data == [(5, 7), (1, 3), (2, 4), (10, 10)]",
            "assert merge_intervals([]) == []",
            "assert merge_intervals([(1, 2), (3, 4)]) == [(1, 2), (3, 4)]",
            "assert merge_intervals([(1, 5), (2, 3), (5, 8)]) == [(1, 8)]",
        ],
    ),
    CodingTask(
        task_id="top_k_frequent",
        title="Top-k frequent",
        entrypoint="top_k_frequent",
        prompt=(
            "Implement `top_k_frequent(items: list[str], k: int) -> list[str]`. Return the k most "
            "frequent strings. Break ties alphabetically ascending. If k is larger than the number "
            "of unique items, return all unique items in ranked order."
        ),
        tests=[
            "assert top_k_frequent(['b', 'a', 'b', 'c', 'a', 'b'], 2) == ['b', 'a']",
            "assert top_k_frequent(['z', 'y', 'x'], 5) == ['x', 'y', 'z']",
            "assert top_k_frequent([], 3) == []",
            "assert top_k_frequent(['aa', 'b', 'aa', 'b'], 1) == ['aa']",
        ],
    ),
    CodingTask(
        task_id="duration_seconds",
        title="Duration parser",
        entrypoint="parse_duration_seconds",
        prompt=(
            "Implement `parse_duration_seconds(text: str) -> int`. Parse compact duration strings "
            "containing days, hours, minutes, and seconds, such as '2d 3h 4m 5s'. Units may appear "
            "in any order with optional spaces. Valid units are d, h, m, s."
        ),
        tests=[
            "assert parse_duration_seconds('1h 2m 3s') == 3723",
            "assert parse_duration_seconds('2d3h') == 183600",
            "assert parse_duration_seconds('45s') == 45",
            "assert parse_duration_seconds('0m') == 0",
            "assert parse_duration_seconds('5m 1d') == 86700",
        ],
    ),
    CodingTask(
        task_id="normalize_path",
        title="Normalize POSIX path",
        entrypoint="normalize_path",
        prompt=(
            "Implement `normalize_path(path: str) -> str` for POSIX-style paths. Collapse repeated "
            "slashes, remove '.', resolve '..' without going above root for absolute paths, and "
            "preserve whether the input was absolute. Return '.' for an empty relative result."
        ),
        tests=[
            "assert normalize_path('/a//b/./c/../') == '/a/b'",
            "assert normalize_path('a/b/../../c') == 'c'",
            "assert normalize_path('../../a') == '../../a'",
            "assert normalize_path('/') == '/'",
            "assert normalize_path('./') == '.'",
        ],
    ),
    CodingTask(
        task_id="stable_dedupe",
        title="Stable dedupe",
        entrypoint="stable_dedupe",
        prompt=(
            "Implement `stable_dedupe(values: list[dict], key: str) -> list[dict]`. Keep the first "
            "dictionary for each distinct value of `key`, preserving input order. Missing keys count "
            "as None. Do not mutate dictionaries."
        ),
        tests=[
            "rows = [{'id': 2, 'v': 'a'}, {'id': 2, 'v': 'b'}, {'v': 'x'}, {'v': 'y'}, {'id': 3}]\nres = stable_dedupe(rows, 'id')\nassert res == [{'id': 2, 'v': 'a'}, {'v': 'x'}, {'id': 3}]\nassert res[0] is not rows[0]",
            "assert stable_dedupe([], 'id') == []",
            "assert stable_dedupe([{'id': 1}, {'id': 2}], 'id') == [{'id': 1}, {'id': 2}]",
        ],
    ),
]


def parse_csv_ints(value: str) -> list[int]:
    result = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not result:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return result


def read_litellm_master_key(path: Path) -> str | None:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("LITELLM_MASTER_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        return None
    return None


def resolve_api_key(explicit: str | None) -> str:
    if explicit:
        return explicit
    for env_name in ("OPENAI_API_KEY", "LITELLM_API_KEY"):
        if os.environ.get(env_name):
            return os.environ[env_name]
    key = read_litellm_master_key(Path.home() / "litellm_secrets.env")
    if key:
        return key
    raise SystemExit("No API key found. Pass --api-key or set OPENAI_API_KEY/LITELLM_API_KEY.")


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def post_json(url: str, api_key: str, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read().decode("utf-8"))


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout_s: float,
    seed: int,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    started = time.perf_counter()
    try:
        data = post_json(
            base_url.rstrip("/") + "/chat/completions",
            api_key,
            payload,
            timeout_s,
        )
        latency_s = time.perf_counter() - started
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "ok": True,
            "latency_s": latency_s,
            "content": message.get("content") or "",
            "usage": data.get("usage") or {},
            "finish_reason": choice.get("finish_reason"),
        }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        latency_s = time.perf_counter() - started
        return {
            "ok": False,
            "latency_s": latency_s,
            "error": f"{type(exc).__name__}: {exc}",
            "usage": {},
        }


def run_one_throughput_request(args: argparse.Namespace, request_id: int, prompt: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": "You are a precise senior software engineer."},
        {"role": "user", "content": prompt},
    ]
    result = chat_completion(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        messages=messages,
        max_tokens=args.throughput_max_tokens,
        timeout_s=args.timeout,
        seed=args.seed + request_id,
        temperature=args.temperature,
    )
    content = result.pop("content", "") or ""
    result.update(
        {
            "request_id": request_id,
            "prompt_id": request_id % len(THROUGHPUT_PROMPTS),
            "content_chars": len(content),
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest() if content else None,
        }
    )
    return result


def summarize_throughput(samples: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    ok = [sample for sample in samples if sample.get("ok")]
    failed = [sample for sample in samples if not sample.get("ok")]
    latencies = [float(sample["latency_s"]) for sample in ok]
    prompt_tokens = sum(int((sample.get("usage") or {}).get("prompt_tokens") or 0) for sample in ok)
    completion_tokens = sum(int((sample.get("usage") or {}).get("completion_tokens") or 0) for sample in ok)
    total_tokens = sum(int((sample.get("usage") or {}).get("total_tokens") or 0) for sample in ok)
    return {
        "requests_total": len(samples),
        "requests_ok": len(ok),
        "requests_failed": len(failed),
        "wall_s": round(wall_s, 6),
        "request_per_s": round(len(ok) / wall_s, 6) if wall_s > 0 else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "completion_tokens_per_s": round(completion_tokens / wall_s, 6) if wall_s > 0 else None,
        "total_tokens_per_s": round(total_tokens / wall_s, 6) if wall_s > 0 else None,
        "latency_avg_s": round(statistics.mean(latencies), 6) if latencies else None,
        "latency_p50_s": round(percentile(latencies, 50), 6) if latencies else None,
        "latency_p95_s": round(percentile(latencies, 95), 6) if latencies else None,
        "latency_max_s": round(max(latencies), 6) if latencies else None,
    }


def run_throughput(args: argparse.Namespace, raw_path: Path) -> list[dict[str, Any]]:
    summaries = []
    for concurrency in args.concurrency:
        total_requests = max(concurrency, args.requests)
        prompts = [THROUGHPUT_PROMPTS[i % len(THROUGHPUT_PROMPTS)] for i in range(total_requests)]
        started = time.perf_counter()
        samples = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(run_one_throughput_request, args, request_id, prompt)
                for request_id, prompt in enumerate(prompts)
            ]
            for future in concurrent.futures.as_completed(futures):
                samples.append(future.result())
        wall_s = time.perf_counter() - started
        summary = summarize_throughput(samples, wall_s)
        summary["concurrency"] = concurrency
        summaries.append(summary)
        append_jsonl(raw_path, {"type": "throughput", "concurrency": concurrency, "samples": samples, "summary": summary})
        p50 = f"{summary['latency_p50_s']}s" if summary["latency_p50_s"] is not None else "n/a"
        p95 = f"{summary['latency_p95_s']}s" if summary["latency_p95_s"] is not None else "n/a"
        print(
            f"throughput c={concurrency}: ok={summary['requests_ok']}/{summary['requests_total']} "
            f"out_tok_s={summary['completion_tokens_per_s']} total_tok_s={summary['total_tokens_per_s']} "
            f"p50={p50} p95={p95}",
            flush=True,
        )
    return summaries


def extract_code(text: str, entrypoint: str | None = None) -> str:
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    if entrypoint:
        match = re.search(rf"(?m)^(def\s+{re.escape(entrypoint)}\s*\()", text)
        if match:
            return text[match.start() :].strip()
    generic = re.search(r"(?m)^(from\s+\S+\s+import\s+.+|import\s+\S+|def\s+\w+\s*\()", text)
    if generic:
        return text[generic.start() :].strip()
    return text.strip().strip("`").strip()


def _limit_child_process(timeout_s: int) -> None:
    if os.name != "posix":
        return
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (max(1, timeout_s), max(2, timeout_s + 1)))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (OSError, ValueError):
        pass


def run_python_task_tests(task: CodingTask, code: str, work_dir: Path, timeout_s: int) -> dict[str, Any]:
    task_dir = work_dir / task.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = task_dir / "candidate.py"
    test_path = task_dir / "test_candidate.py"
    candidate_path.write_text(code + "\n", encoding="utf-8")
    test_body = "\n".join(task.tests)
    test_path.write_text(
        f"import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location(\"candidate\", \"{candidate_path.name}\")\n"
        f"candidate = importlib.util.module_from_spec(spec)\n"
        f"assert spec.loader is not None\n"
        f"spec.loader.exec_module(candidate)\n"
        f"{task.entrypoint} = candidate.{task.entrypoint}\n\n"
        f"{test_body}\nprint(\"OK\")\n",
        encoding="utf-8",
    )
    preexec_fn = (lambda: _limit_child_process(timeout_s)) if os.name == "posix" else None
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, "-I", test_path.name],
            cwd=str(task_dir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "")},
            preexec_fn=preexec_fn,
            check=False,
        )
        elapsed = time.perf_counter() - started
        return {
            "passed": completed.returncode == 0,
            "returncode": completed.returncode,
            "elapsed_s": round(elapsed, 6),
            "stdout": completed.stdout[-2000:],
            "stderr": completed.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - started
        return {
            "passed": False,
            "returncode": None,
            "elapsed_s": round(elapsed, 6),
            "stdout": (exc.stdout or "")[-2000:] if isinstance(exc.stdout, str) else "",
            "stderr": "timeout",
        }


def run_accuracy(args: argparse.Namespace, raw_path: Path, run_dir: Path) -> dict[str, Any]:
    results = []
    generated_dir = run_dir / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = (
        "You are a coding assistant. Return only Python code for the requested function. "
        "Do not include explanations, markdown outside the code, tests, input(), or file/network access."
    )
    with tempfile.TemporaryDirectory(prefix="coding-bench-") as tmp:
        tmp_path = Path(tmp)
        for index, task in enumerate(CODING_TASKS):
            user_prompt = (
                f"Task: {task.title}\n"
                f"{task.prompt}\n\n"
                f"Return a complete Python implementation containing `{task.entrypoint}`."
            )
            response = chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=args.accuracy_max_tokens,
                timeout_s=args.timeout,
                seed=args.seed + 10_000 + index,
                temperature=args.temperature,
            )
            code = extract_code(response.get("content", ""), task.entrypoint)
            (generated_dir / f"{task.task_id}.py").write_text(code + "\n", encoding="utf-8")
            grade = (
                run_python_task_tests(task, code, tmp_path, args.test_timeout)
                if response.get("ok")
                else {"passed": False, "stderr": response.get("error", "request failed")}
            )
            item = {
                "task_id": task.task_id,
                "title": task.title,
                "ok": bool(response.get("ok")),
                "passed": bool(grade.get("passed")),
                "latency_s": response.get("latency_s"),
                "usage": response.get("usage") or {},
                "finish_reason": response.get("finish_reason"),
                "grade": grade,
            }
            results.append(item)
            append_jsonl(raw_path, {"type": "accuracy", "task": dataclasses.asdict(task), "result": item})
            print(
                f"accuracy {task.task_id}: {'PASS' if item['passed'] else 'FAIL'} "
                f"latency={round(float(item['latency_s'] or 0), 3)}s",
                flush=True,
            )
    passed = sum(1 for result in results if result["passed"])
    summary = {
        "tasks_total": len(results),
        "tasks_passed": passed,
        "accuracy": round(passed / len(results), 6) if results else None,
        "results": results,
    }
    return summary


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def write_markdown_summary(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# LLM benchmark: {summary['model']}",
        "",
        f"- UTC time: `{summary['created_utc']}`",
        f"- Base URL: `{summary['base_url']}`",
        f"- Temperature: `{summary['temperature']}`",
        f"- Seed: `{summary['seed']}`",
        "",
    ]
    if summary.get("throughput"):
        lines.extend(["## Throughput", "", "| Concurrency | OK | Output tok/s | Total tok/s | P50 latency | P95 latency |", "|---:|---:|---:|---:|---:|---:|"])
        for item in summary["throughput"]:
            lines.append(
                f"| {item['concurrency']} | {item['requests_ok']}/{item['requests_total']} | "
                f"{item['completion_tokens_per_s']} | {item['total_tokens_per_s']} | "
                f"{item['latency_p50_s']} | {item['latency_p95_s']} |"
            )
        lines.append("")
    if summary.get("accuracy"):
        acc = summary["accuracy"]
        lines.extend(
            [
                "## Coding Accuracy",
                "",
                f"- Passed: `{acc['tasks_passed']}/{acc['tasks_total']}`",
                f"- Accuracy: `{acc['accuracy']}`",
                "",
                "| Task | Result |",
                "|---|---|",
            ]
        )
        for item in acc["results"]:
            lines.append(f"| `{item['task_id']}` | {'PASS' if item['passed'] else 'FAIL'} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:4000/v1"))
    parser.add_argument("--model", default=os.environ.get("LLM_BENCH_MODEL", "qwen3-coder-next"))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--suite", choices=("all", "throughput", "accuracy"), default="all")
    parser.add_argument("--out-dir", type=Path, default=Path.home() / "benchmarks" / "results")
    parser.add_argument("--concurrency", type=parse_csv_ints, default=[1, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=32, help="Total requests per concurrency level.")
    parser.add_argument("--throughput-max-tokens", type=int, default=256)
    parser.add_argument("--accuracy-max-tokens", type=int, default=700)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--test-timeout", type=int, default=5)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.api_key = resolve_api_key(args.api_key)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    created_utc = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    run_dir = args.out_dir / f"{created_utc}-{safe_model}"
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_path = run_dir / "raw.jsonl"

    summary: dict[str, Any] = {
        "created_utc": created_utc,
        "model": args.model,
        "base_url": args.base_url,
        "suite": args.suite,
        "seed": args.seed,
        "temperature": args.temperature,
        "throughput": None,
        "accuracy": None,
    }
    print(f"Writing results to {run_dir}", flush=True)
    if args.suite in ("all", "throughput"):
        summary["throughput"] = run_throughput(args, raw_path)
    if args.suite in ("all", "accuracy"):
        summary["accuracy"] = run_accuracy(args, raw_path, run_dir)

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_markdown_summary(run_dir / "summary.md", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




