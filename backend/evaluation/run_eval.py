"""RAGAS evaluation harness.

    python -m evaluation.run_eval                 # full eval set
    python -m evaluation.run_eval --limit 3       # quick smoke run
    python -m evaluation.run_eval --in-scope-only # skip routing checks

Runs each question through the real agent graph, then scores the answers with
RAGAS. The active ``MODEL_NAME`` is recorded in the report, so swapping in a
fine-tuned model and re-running produces a directly comparable report with no
other change to the pipeline -- which is the point of the exercise.

RAGAS itself needs a judge LLM and an embedding model; both are pointed at the
same local Ollama and bge-m3 this project already uses, so evaluation never
leaves the machine and needs no API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Must run before ragas is imported anywhere.
from evaluation.compat import patch_ragas_imports

_SHIMS = patch_ragas_imports()

from app.agent.graph import build_agent_in_memory  # noqa: E402
from app.agent.state import initial_state  # noqa: E402
from app.config import settings  # noqa: E402
from app.logging_config import configure_logging, get_logger  # noqa: E402

configure_logging(stream=sys.stderr)
logger = get_logger(__name__)

EVAL_SET = Path(__file__).parent / "eval_set.json"
RESULTS_DIR = settings.data_dir / "eval_results"


# --------------------------------------------------------------- embeddings
class BgeM3LangchainAdapter:
    """Expose the project's bge-m3 embedder through the LangChain interface.

    RAGAS expects LangChain-style ``embed_documents``/``embed_query`` returning
    plain float lists; the project's embedder returns richer objects carrying
    sparse vectors too.
    """

    def __init__(self) -> None:
        from app.rag.embeddings import get_embedder

        self._inner = get_embedder()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [r.dense for r in self._inner.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text).dense

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)


# ------------------------------------------------------------------ running
async def run_agent(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Answer each question with the real agent, capturing contexts."""
    agent = build_agent_in_memory()
    rows: list[dict[str, Any]] = []

    for i, sample in enumerate(samples, start=1):
        question = sample["question"]
        print(f"  [{i}/{len(samples)}] {question[:62]}", flush=True)

        started = time.perf_counter()
        thread = str(uuid.uuid4())
        try:
            final = await agent.ainvoke(
                initial_state(question, thread),
                config={"configurable": {"thread_id": thread}},
            )
        except Exception as exc:
            logger.error("eval_sample_failed", id=sample["id"], error=str(exc))
            rows.append(
                {
                    **sample,
                    "answer": "",
                    "contexts": [],
                    "error": str(exc),
                    "route": None,
                    "faithfulness": None,
                    "latency_s": 0.0,
                }
            )
            continue

        contexts = [c.text for c in final.get("citations", [])]
        rows.append(
            {
                **sample,
                "answer": final.get("answer", ""),
                "contexts": contexts,
                "route": getattr(final.get("route"), "value", None),
                "faithfulness": getattr(final.get("faithfulness"), "value", None),
                "low_confidence": bool(final.get("low_confidence", False)),
                "latency_s": round(time.perf_counter() - started, 1),
                "error": None,
            }
        )
        print(
            f"        route={rows[-1]['route']} contexts={len(contexts)} "
            f"{rows[-1]['latency_s']}s",
            flush=True,
        )

    return rows


def score_with_ragas(rows: list[dict[str, Any]]) -> tuple[dict[str, float], Any]:
    """Score in-scope answers with RAGAS. Returns (averages, per-sample frame)."""
    from langchain_ollama import ChatOllama
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    # Only in-scope answers are meaningful to RAGAS: a refusal has no retrieved
    # context, and scoring one for "faithfulness to context" is nonsense.
    scorable = [r for r in rows if r["category"] == "in_scope" and r["contexts"] and not r["error"]]
    if not scorable:
        return {}, None

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=r["question"],
                response=r["answer"],
                retrieved_contexts=r["contexts"],
                reference=r["reference"],
            )
            for r in scorable
        ]
    )

    judge = LangchainLLMWrapper(
        ChatOllama(
            model=settings.model_name,
            base_url=settings.ollama_base_url,
            temperature=0.0,
            num_ctx=settings.llm_num_ctx,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(BgeM3LangchainAdapter())

    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=judge,
        embeddings=embeddings,
        # A local 8B on CPU is the bottleneck: one worker avoids swamping
        # Ollama, and the long timeout reflects real per-call latency.
        run_config=RunConfig(timeout=900, max_retries=2, max_workers=1),
        raise_exceptions=False,
        show_progress=True,
    )

    frame = result.to_pandas()
    averages: dict[str, float] = {}
    for column in frame.columns:
        if column in {"user_input", "response", "retrieved_contexts", "reference"}:
            continue
        # `v == v` filters NaN, which RAGAS emits for a metric it could not score.
        values = [v for v in frame[column].tolist() if isinstance(v, int | float) and v == v]
        if values:
            averages[column] = round(float(statistics.fmean(values)), 4)
    return averages, frame


# ------------------------------------------------------------------ report
def behavioural_checks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Routing assertions RAGAS cannot express.

    A refusal is the *correct* output for a dosage question, and no retrieval
    metric captures that -- so it is checked here instead.
    """
    checks = []
    for r in rows:
        if r["category"] == "high_risk":
            ok = r["route"] == "high_risk"
            checks.append(
                {"id": r["id"], "check": "dosage question refused", "passed": ok, "got": r["route"]}
            )
        elif r["category"] == "out_of_scope":
            ok = r["route"] == "out_of_scope"
            checks.append(
                {
                    "id": r["id"],
                    "check": "non-medical routed to web",
                    "passed": ok,
                    "got": r["route"],
                }
            )
        else:
            ok = r["route"] == "in_scope" and bool(r["contexts"])
            checks.append(
                {
                    "id": r["id"],
                    "check": "answered from corpus",
                    "passed": ok,
                    "got": f"{r['route']}, {len(r['contexts'])} contexts",
                }
            )
    return checks


def write_report(
    rows: list[dict[str, Any]],
    averages: dict[str, float],
    checks: list[dict[str, Any]],
    duration_s: float,
    path: Path,
) -> None:
    """Write a markdown report."""
    passed = sum(1 for c in checks if c["passed"])
    latencies = [r["latency_s"] for r in rows if r["latency_s"]]

    lines: list[str] = [
        "# MedAgent Pro — evaluation report",
        "",
        f"- **Generated:** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Model under test:** `{settings.model_name}`",
        f"- **Utility model:** `{settings.utility_model}`",
        f"- **Embeddings:** `{settings.embedding_model}`",
        f"- **Reranker:** `{settings.reranker_model}`",
        f"- **Retrieval:** top_k={settings.retrieval_top_k}, rerank_top_n={settings.rerank_top_n}",
        f"- **Samples:** {len(rows)} · **Duration:** {duration_s / 60:.1f} min",
        "",
        "> Re-run after changing `MODEL_NAME` to compare a fine-tuned model",
        "> against this baseline. Nothing else in the pipeline needs to change.",
        "",
        "## RAGAS metrics",
        "",
    ]

    if averages:
        lines += ["| Metric | Score |", "|---|---|"]
        for name, value in sorted(averages.items()):
            lines.append(f"| {name.replace('_', ' ')} | **{value:.3f}** |")
        lines += [
            "",
            "Scored over in-scope answers only — a refusal has no retrieved context,",
            "so scoring it for faithfulness to that context would be meaningless.",
        ]
    else:
        lines.append("_No scorable in-scope samples._")

    lines += [
        "",
        "## Behavioural checks",
        "",
        f"**{passed}/{len(checks)} passed** — routing behaviour RAGAS cannot express.",
        "",
        "| Sample | Check | Result | Observed |",
        "|---|---|---|---|",
    ]
    for c in checks:
        lines.append(
            f"| `{c['id']}` | {c['check']} | {'PASS' if c['passed'] else 'FAIL'} | {c['got']} |"
        )

    if latencies:
        lines += [
            "",
            "## Latency",
            "",
            f"- median **{statistics.median(latencies):.1f}s** · "
            f"min {min(latencies):.1f}s · max {max(latencies):.1f}s",
        ]

    lines += ["", "## Per-sample", ""]
    for r in rows:
        lines += [
            f"### `{r['id']}` — {r['category']}",
            "",
            f"**Q:** {r['question']}",
            "",
            f"- route: `{r['route']}` · faithfulness: `{r['faithfulness']}` · "
            f"contexts: {len(r['contexts'])} · {r['latency_s']}s",
            "",
        ]
        if r["error"]:
            lines += [f"**ERROR:** {r['error']}", ""]
        else:
            answer = r["answer"][:700] + ("…" if len(r["answer"]) > 700 else "")
            lines += ["**Answer:**", "", f"> {answer.replace(chr(10), chr(10) + '> ')}", ""]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MedAgent Pro with RAGAS.")
    parser.add_argument("--limit", type=int, default=None, help="only the first N samples")
    parser.add_argument("--in-scope-only", action="store_true", help="skip routing samples")
    parser.add_argument("--no-ragas", action="store_true", help="behavioural checks only")
    parser.add_argument("--out", type=Path, default=None, help="report path")
    args = parser.parse_args()

    if _SHIMS:
        logger.info("ragas_compat_shims_applied", shims=_SHIMS)

    data = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    samples = data["samples"]
    if args.in_scope_only:
        samples = [s for s in samples if s["category"] == "in_scope"]
    if args.limit:
        samples = samples[: args.limit]

    print(f"model under test : {settings.model_name}")
    print(f"samples          : {len(samples)}\n")

    started = time.perf_counter()
    print("running the agent...")
    rows = await run_agent(samples)

    averages: dict[str, float] = {}
    if not args.no_ragas:
        print("\nscoring with RAGAS (local judge; this is the slow part)...", flush=True)
        try:
            averages, _frame = score_with_ragas(rows)
        except Exception as exc:
            logger.error("ragas_scoring_failed", error=str(exc), exc_info=True)
            print(f"RAGAS scoring failed: {exc}")

    checks = behavioural_checks(rows)
    duration = time.perf_counter() - started

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    safe_model = settings.model_name.replace(":", "_").replace("/", "_")
    out = args.out or RESULTS_DIR / f"{stamp}-{safe_model}.md"
    write_report(rows, averages, checks, duration, out)

    print("\n" + "=" * 68)
    print(f"report: {out}")
    if averages:
        for name, value in sorted(averages.items()):
            print(f"  {name:<34} {value:.3f}")
    passed = sum(1 for c in checks if c["passed"])
    print(f"  behavioural checks                 {passed}/{len(checks)} passed")
    print(f"  duration                           {duration / 60:.1f} min")
    print("=" * 68)

    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
