#!/usr/bin/env python3
"""A colourful, video-friendly runner which keeps coding_benchmark.py's methodology."""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import coding_benchmark as bench


ROOT = Path(__file__).resolve().parent
ESC, RESET, BOLD = "\033[", "\033[0m", "\033[1m"
CYAN, GREEN, YELLOW, MAGENTA, RED = "\033[96m", "\033[92m", "\033[93m", "\033[95m", "\033[91m"


WIDTH = 60


def banner(text: str) -> None:
    label = text[: WIDTH - 2].ljust(WIDTH - 2)
    print(f"\n{MAGENTA}{BOLD}+{'-' * WIDTH}+\n| {label} |\n+{'-' * WIDTH}+{RESET}", flush=True)


def bar(done: int, total: int, width: int = 24) -> str:
    filled = round(width * done / total) if total else 0
    return "█" * filled + "░" * (width - filled)


def live_progress(message: str) -> None:
    """Redraw one line on a terminal; keep plain logs readable when redirected."""
    if sys.stdout.isatty():
        print(f"\r\033[2K{message}", end="", flush=True)
    else:
        print(message, flush=True)



VIDEO_THINKING = False
VIDEO_CHAT_TEMPLATE_KWARGS = True


def video_chat_completion(*, base_url, api_key, model, messages, max_tokens, timeout_s, seed, temperature=0.0):
    """Request format used for the video benchmark, including thinking control."""
    payload = {
        "model": model, "messages": messages, "temperature": temperature, "top_p": 1,
        "max_tokens": max_tokens, "seed": seed,
    }
    # vLLM/Qwen accepts this extension.  OpenAI-compatible engines such as
    # NInfer intentionally reject unknown template options, so make it opt-in.
    if VIDEO_CHAT_TEMPLATE_KWARGS:
        payload["chat_template_kwargs"] = {"enable_thinking": VIDEO_THINKING}
    started = time.perf_counter()
    try:
        data = bench.post_json(base_url.rstrip("/") + "/chat/completions", api_key, payload, timeout_s)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {"ok": True, "latency_s": time.perf_counter() - started,
                "content": message.get("content") or "", "usage": data.get("usage") or {},
                "finish_reason": choice.get("finish_reason")}
    except Exception as exc:
        return {"ok": False, "latency_s": time.perf_counter() - started,
                "error": f"{type(exc).__name__}: {exc}", "usage": {}}


def visual_throughput(args, raw_path: Path) -> list[dict]:
    summaries = []
    for stage, concurrency in enumerate(args.concurrency, 1):
        total = max(concurrency, args.requests)
        prompts = [bench.THROUGHPUT_PROMPTS[i % len(bench.THROUGHPUT_PROMPTS)] for i in range(total)]
        banner(f"THROUGHPUT {stage}/{len(args.concurrency)}  ·  CONCURRENCY ×{concurrency}")
        print(f"{CYAN}{total} prompts · generating code{RESET}", flush=True)
        started, samples = time.perf_counter(), []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(bench.run_one_throughput_request, args, i, prompt) for i, prompt in enumerate(prompts)]
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                sample = future.result()
                samples.append(sample)
                elapsed = time.perf_counter() - started
                tokens = sum(int((s.get("usage") or {}).get("completion_tokens") or 0) for s in samples)
                rate = tokens / elapsed if elapsed else 0
                colour = GREEN if sample.get("ok") else RED
                mark = "✓" if sample.get("ok") else "✗"
                live_progress(
                    f"{colour}{mark}{RESET} [{bar(done, total, 18)}] {done:>2}/{total} · "
                    f"{rate:>5.1f} tok/s · {sample.get('latency_s', 0):.2f}s"
                )
        wall = time.perf_counter() - started
        summary = bench.summarize_throughput(samples, wall)
        summary["concurrency"] = concurrency
        summaries.append(summary)
        bench.append_jsonl(raw_path, {"type": "throughput", "concurrency": concurrency, "samples": samples, "summary": summary})
        if sys.stdout.isatty():
            print()
        print(f"{GREEN}{BOLD}ROUND COMPLETE{RESET}", flush=True)
        if summary["completion_tokens_per_s"] is None:
            print(f"{RED}No valid responses · {summary['requests_failed']}/{total} failed{RESET}\n", flush=True)
        else:
            print(f"{summary['completion_tokens_per_s']:.1f} out tok/s · P95 {summary['latency_p95_s']:.2f}s · "
                  f"{summary['requests_ok']}/{total} OK\n", flush=True)
    return summaries


def visual_accuracy(args, raw_path: Path, run_dir: Path) -> dict:
    banner("CODE CORRECTNESS  •  6 HIDDEN TESTS")
    results, generated = [], run_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    system = "You are a coding assistant. Return only Python code for the requested function. Do not include explanations, markdown outside the code, tests, input(), or file/network access."
    with tempfile.TemporaryDirectory(prefix="coding-bench-") as temporary:
        work = Path(temporary)
        for index, task in enumerate(bench.CODING_TASKS, 1):
            print(f"{YELLOW}▶ CHALLENGE {index}/6{RESET} · {BOLD}{task.title}{RESET}", flush=True)
            print("  Asking the model…", flush=True)
            response = bench.chat_completion(base_url=args.base_url, api_key=args.api_key, model=args.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": f"Task: {task.title}\n{task.prompt}\n\nReturn a complete Python implementation containing `{task.entrypoint}`."}],
                max_tokens=args.accuracy_max_tokens, timeout_s=args.timeout, seed=args.seed + 10000 + index - 1, temperature=args.temperature)
            code = bench.extract_code(response.get("content", ""), task.entrypoint)
            (generated / f"{task.task_id}.py").write_text(code + "\n", encoding="utf-8")
            grade = bench.run_python_task_tests(task, code, work, args.test_timeout) if response.get("ok") else {"passed": False, "stderr": response.get("error", "request failed")}
            item = {"task_id": task.task_id, "title": task.title, "ok": bool(response.get("ok")), "passed": bool(grade.get("passed")), "latency_s": response.get("latency_s"), "usage": response.get("usage") or {}, "finish_reason": response.get("finish_reason"), "grade": grade}
            results.append(item); bench.append_jsonl(raw_path, {"type": "accuracy", "task": bench.dataclasses.asdict(task), "result": item})
            colour, mark = (GREEN, "PASS ✓") if item["passed"] else (RED, "FAIL ✗")
            print(f"{colour}{BOLD}{mark}{RESET}  {item['latency_s']:.2f}s  •  output {item['usage'].get('completion_tokens', 0)} tokens\n", flush=True)
    passed = sum(r["passed"] for r in results)
    return {"tasks_total": len(results), "tasks_passed": passed, "accuracy": passed / len(results), "results": results}


def write_video_summary(run_dir: Path, summary: dict) -> None:
    lines = [f"# Coding benchmark — {summary['model']}", "", "## Throughput", "", "| Concurrency | Output tok/s | Total tok/s | P95 latency |", "|---:|---:|---:|---:|"]
    for x in summary["throughput"] or []: lines.append(f"| {x['concurrency']} | {x['completion_tokens_per_s']:.2f} | {x['total_tokens_per_s']:.2f} | {x['latency_p95_s']:.2f}s |")
    a = summary.get("accuracy")
    if a: lines += ["", "## Code correctness", "", f"**{a['tasks_passed']}/{a['tasks_total']} passed ({a['accuracy']:.1%})**"]
    (run_dir / "video-summary-en.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = bench.build_parser()
    parser.description = "Colourful live coding benchmark for recording."
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen's internal thinking mode (off by default for code-only grading).")
    parser.add_argument("--no-chat-template-kwargs", action="store_true", help="Omit vLLM-only chat_template_kwargs for strict OpenAI-compatible APIs such as NInfer.")
    args = parser.parse_args()
    global VIDEO_THINKING, VIDEO_CHAT_TEMPLATE_KWARGS
    VIDEO_THINKING = args.thinking
    VIDEO_CHAT_TEMPLATE_KWARGS = not args.no_chat_template_kwargs
    bench.chat_completion = video_chat_completion
    args.api_key = bench.resolve_api_key(args.api_key)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out_dir / f"{stamp}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.model)}"
    run_dir.mkdir(); raw = run_dir / "raw.jsonl"
    banner("LOCAL AI CODING BENCHMARK  •  LIVE")
    endpoint = args.base_url.replace("http://", "").replace("https://", "")
    print(f"{CYAN}Model:{RESET} {args.model}", flush=True)
    print(f"{CYAN}Endpoint:{RESET} {endpoint}", flush=True)
    print(f"{CYAN}Run:{RESET} {run_dir.name}", flush=True)
    print(f"{CYAN}Thinking:{RESET} {'ON' if args.thinking else 'OFF (fair code grading)'}", flush=True)
    summary = {"created_utc": stamp, "model": args.model, "base_url": args.base_url, "suite": args.suite, "seed": args.seed, "temperature": args.temperature, "throughput": None, "accuracy": None}
    if args.suite in ("all", "throughput"): summary["throughput"] = visual_throughput(args, raw)
    if args.suite in ("all", "accuracy"): summary["accuracy"] = visual_accuracy(args, raw, run_dir)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    bench.write_markdown_summary(run_dir / "summary.md", summary); write_video_summary(run_dir, summary)
    banner("FINAL SCORECARD")
    for item in summary.get("throughput") or []:
        if item["completion_tokens_per_s"] is None:
            print(f"×{item['concurrency']:<2}  no valid responses", flush=True)
        else:
            print(f"×{item['concurrency']:<2}  {item['completion_tokens_per_s']:>6.1f} out tok/s  ·  P95 {item['latency_p95_s']:.2f}s", flush=True)
    accuracy = summary.get("accuracy")
    if accuracy:
        colour = GREEN if accuracy['tasks_passed'] == accuracy['tasks_total'] else YELLOW
        print(f"{colour}CODE: {accuracy['tasks_passed']}/{accuracy['tasks_total']} PASS ({accuracy['accuracy']:.0%}){RESET}", flush=True)
        passed = [item['task_id'] for item in accuracy['results'] if item['passed']]
        if passed:
            print(f"{GREEN}VALIDATED:{RESET} " + ", ".join(passed), flush=True)
    return 0


if __name__ == "__main__": raise SystemExit(main())
