"""Command line: rag serve | ingest | ask | eval | compare | calibrate-cache"""

from __future__ import annotations

import argparse
import asyncio
import sys
import warnings

from rag.config import Settings, load_settings
from rag.container import build
from rag.observability.setup import setup_observability

OFFLINE_NOTE = "Offline mode (no OPENAI_API_KEY): scores describe the stand-ins, not OpenAI.\n"


def _table(rows: list[dict]) -> str:
    names = list(rows[0])
    cells = [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()] for r in rows]
    widths = [max(len(n), *(len(c[i]) for c in cells)) for i, n in enumerate(names)]
    lines = ["  ".join(n.ljust(w) for n, w in zip(names, widths, strict=True))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells]
    return "\n".join(line.rstrip() for line in lines)


async def ingest(settings: Settings) -> int:
    if not settings.vector_store.url:
        print(
            "vector_store.url is empty, so the index lives inside the server process.\n"
            "`rag serve` indexes on start-up. This run only checks that indexing works."
        )
    c = build(settings)
    try:
        print(_table([(await c.ingest()).as_dict()]))
    finally:
        await c.close()
    return 0


async def ask(settings: Settings, question: str) -> int:
    c = build(settings)
    try:
        await c.ingest()
        res = await c.pipeline.run(question)
    finally:
        await c.close()
    print(f"{res.answer}\n")
    for s in res.sources:
        print(f"  [{s['number']}] {s['title']}, {s['section'] or 'no section'}")
    print(f"\n{res.outcome}, {res.trace['total_ms']:.0f} ms, ${res.trace['cost_usd']:.6f}")
    for s in res.trace["spans"]:
        print(f"  {s['start_ms']:8.1f} ms  {s['name']:<18}{s['duration_ms']:8.1f} ms")
    return 0


async def evaluate(settings: Settings, limit: int | None) -> int:
    from rag.evaluation.runner import run_eval

    report, path = await run_eval(settings, limit)
    if settings.offline:
        print(OFFLINE_NOTE)
    summary = report["summary"]
    for case in report["cases"]:
        mark = "FAIL" if case["problems"] else "ok  "
        print(f"{mark} {case['case']['id']:<18}{case['outcome']:<11}{'; '.join(case['problems'])}")
    print()
    print(
        _table(
            [
                {
                    "metric": name,
                    "value": "n/a" if value is None else f"{value:.3f}",
                    "gate": summary["gates"].get(name, "-"),
                    "result": "MISSED" if name in summary["failed_gates"] else "ok",
                }
                for name, value in summary["metrics"].items()
            ]
        )
    )
    print(
        f"\np50 {summary['latency_p50_ms']:.0f} ms, p95 {summary['latency_p95_ms']:.0f} ms, "
        f"cost ${summary['total_cost_usd']:.5f}\nreport: {path}"
    )
    return 1 if summary["failed_gates"] else 0


async def compare(settings: Settings) -> int:
    from rag.evaluation.runner import compare_retrieval

    if settings.offline:
        print(OFFLINE_NOTE)
    print(_table(await compare_retrieval(settings)))
    return 0


async def calibrate(settings: Settings) -> int:
    from rag.evaluation.runner import calibrate_cache

    pairs, table = await calibrate_cache(settings)
    if settings.offline:
        print(OFFLINE_NOTE)
    print(_table(pairs), _table(table), sep="\n\n")
    print(f"\ncurrent threshold: {settings.cache.semantic_threshold}")
    return 0


def main() -> None:
    warnings.filterwarnings("ignore", message="Payload indexes have no effect")
    parser = argparse.ArgumentParser(prog="rag", description="RAG chatbot")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="start the API and the web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("ingest", help="index the corpus folder")
    sub.add_parser("ask", help="ask one question").add_argument("question")
    sub.add_parser("eval", help="score the golden set").add_argument("--limit", type=int)
    sub.add_parser("compare", help="compare chunking strategies and search modes")
    sub.add_parser("calibrate-cache", help="find a threshold for the semantic cache")
    args = parser.parse_args()

    try:
        settings = load_settings()
    except ValueError as exc:
        sys.exit(f"Configuration error: {exc}")
    if args.command == "serve":
        import uvicorn

        uvicorn.run("rag.api.app:create_app", factory=True, host=args.host, port=args.port)
        return
    settings.observability.log_level = "WARNING"
    setup_observability(settings.observability)
    jobs = {
        "ingest": lambda: ingest(settings),
        "ask": lambda: ask(settings, args.question),
        "eval": lambda: evaluate(settings, args.limit),
        "compare": lambda: compare(settings),
        "calibrate-cache": lambda: calibrate(settings),
    }
    sys.exit(asyncio.run(jobs[args.command]()))


if __name__ == "__main__":
    main()
