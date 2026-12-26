"""Evaluation runner for retrieval and claim verification metrics.

Usage (from my-rag/):
    .\\.venv\\Scripts\\python.exe eval/run_eval.py --mode offline
    .\\.venv\\Scripts\\python.exe eval/run_eval.py --mode live
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

EVAL_DIR = Path(__file__).resolve().parent
MY_RAG_DIR = EVAL_DIR.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from rag_app.services.claim_verification import (
    classify_claim_scores,
    fact_check_claim,
    get_nli_verifier,
)

LABELS = ("supported", "contradicted", "not_found")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def compute_retrieval_metrics(
    ranks: list[int | None],
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    total = len(ranks)
    if total == 0:
        return {f"recall@{k}": 0.0 for k in ks} | {"mrr": 0.0}

    metrics: dict[str, float] = {}
    for k in ks:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        metrics[f"recall@{k}"] = hits / total
    mrr = sum((1.0 / r) for r in ranks if r is not None and r > 0) / total
    metrics["mrr"] = mrr
    return metrics


def compute_label_metrics(
    expected: list[str],
    predicted: list[str],
    labels: tuple[str, ...] = LABELS,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for e, p in zip(expected, predicted) if e == label and p == label)
        fp = sum(1 for e, p in zip(expected, predicted) if e != label and p == label)
        fn = sum(1 for e, p in zip(expected, predicted) if e == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        support = sum(1 for e in expected if e == label)
        out[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return out


def _tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= 2
    }


def _load_sample_chunks(sample_docs_path: Path) -> list[Document]:
    data = json.loads(sample_docs_path.read_text(encoding="utf-8"))
    chunks: list[Document] = []
    for doc in data:
        source = doc["source"]
        for page_info in doc["pages"]:
            chunks.append(
                Document(
                    page_content=page_info["text"],
                    metadata={
                        "document_id": source.replace(".pdf", ""),
                        "source": source,
                        "page": page_info["page"],
                        "section_heading": page_info.get("section_heading"),
                        "version_number": 1,
                        "is_latest": True,
                    },
                )
            )
    return chunks


def _lexical_retrieve(query: str, chunks: list[Document], top_k: int = 5) -> list[Document]:
    q_tokens = _tokens(query)
    scored: list[tuple[float, Document]] = []
    for doc in chunks:
        d_tokens = _tokens(doc.page_content)
        overlap = len(q_tokens & d_tokens)
        score = overlap / len(q_tokens) if q_tokens else 0.0
        scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def _offline_verify_claim(claim: str, docs: list[Document]) -> str:
    """Fast deterministic baseline verifier using token overlap + fact_check_claim."""
    c_tokens = _tokens(claim)
    if not docs or not c_tokens:
        return "not_found"

    best_overlap = 0.0
    best_doc = None
    for doc in docs:
        d_tokens = _tokens(doc.page_content)
        overlap = len(c_tokens & d_tokens) / len(c_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_doc = doc

    if best_doc is None or best_overlap < 0.45:
        return "not_found"

    fc = fact_check_claim(claim, best_doc.page_content)
    if fc.has_contradiction:
        return "contradicted"
    if best_overlap >= 0.6:
        return "supported"
    return "not_found"


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# RAG Evaluation Results (`mode={summary['mode']}`)",
        "",
        f"- **Dataset size:** {summary['dataset_size']} items ({summary['answerable_count']} answerable, {summary['unanswerable_count']} unanswerable)",
        "- **Human review:** All labels in `eval/dataset.json` are flagged `needs_human_review: true`.",
        "",
        "## Retrieval Metrics",
        "",
        "| Metric | Score |",
        "| --- | ---: |",
        f"| Recall@1 | {summary['retrieval']['recall@1']:.3f} |",
        f"| Recall@3 | {summary['retrieval']['recall@3']:.3f} |",
        f"| Recall@5 | {summary['retrieval']['recall@5']:.3f} |",
        f"| MRR | {summary['retrieval']['mrr']:.3f} |",
        "",
        "## Verification Metrics (Per Label)",
        "",
        "| Label | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in LABELS:
        m = summary["verification"][label]
        lines.append(
            f"| `{label}` | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )

    lines.extend(
        [
            "",
            "## Latency (ms)",
            "",
            "| Stage | p50 (ms) | p95 (ms) |",
            "| --- | ---: | ---: |",
            f"| Retrieval | {summary['latency']['retrieval_p50_ms']:.2f} | {summary['latency']['retrieval_p95_ms']:.2f} |",
            f"| Verification | {summary['latency']['verification_p50_ms']:.2f} | {summary['latency']['verification_p95_ms']:.2f} |",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    *,
    mode: str = "offline",
    dataset_path: Path | None = None,
    sample_docs_path: Path | None = None,
    output_path: Path | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    ds_path = dataset_path or (EVAL_DIR / "dataset.json")
    docs_path = sample_docs_path or (EVAL_DIR / "sample_docs.json")
    out_path = output_path or (EVAL_DIR / "results.md")

    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    chunks = _load_sample_chunks(docs_path)

    vector_store = None
    nli = None
    if mode == "live":
        import tempfile

        from rag_app.config import get_settings
        from rag_app.vectorstores.faiss_store import FAISSVectorStore

        settings = get_settings()
        tmp_dir = tempfile.mkdtemp(prefix="rag_eval_")
        vector_store = FAISSVectorStore(
            embedding_model=settings.embedding_model,
            index_dir=tmp_dir,
            top_k=top_k,
        )
        vector_store.add_documents(chunks)
        nli = get_nli_verifier(settings.nli_model)

    ranks: list[int | None] = []
    expected_labels: list[str] = []
    predicted_labels: list[str] = []
    retrieval_ms: list[float] = []
    verification_ms: list[float] = []

    answerable_count = 0
    unanswerable_count = 0

    for item in dataset:
        t0 = time.perf_counter()
        if vector_store is not None:
            hits = vector_store.similarity_search(item["question"], top_k=top_k)
        else:
            hits = _lexical_retrieve(item["question"], chunks, top_k=top_k)
        retrieval_ms.append((time.perf_counter() - t0) * 1000.0)

        if item.get("answerable"):
            answerable_count += 1
            hit_rank = None
            for idx, doc in enumerate(hits, start=1):
                if (
                    doc.metadata.get("source") == item.get("expected_source")
                    and doc.metadata.get("page") == item.get("expected_page")
                ):
                    hit_rank = idx
                    break
            ranks.append(hit_rank)
        else:
            unanswerable_count += 1

        t1 = time.perf_counter()
        if nli is not None:
            pairs = [(doc.page_content, item["claim"]) for doc in hits]
            all_scores = nli.score_pairs(pairs)
            best_label = "not_found"
            priority = {"contradicted": 3, "supported": 2, "not_found": 1}
            for doc, sc in zip(hits, all_scores):
                fc = fact_check_claim(item["claim"], doc.page_content)
                lbl = classify_claim_scores(
                    sc,
                    fc,
                    entailment_threshold=0.7,
                    contradiction_threshold=0.6,
                )
                if priority[lbl] > priority[best_label]:
                    best_label = lbl
            pred_label = best_label
        else:
            pred_label = _offline_verify_claim(item["claim"], hits)
        verification_ms.append((time.perf_counter() - t1) * 1000.0)

        expected_labels.append(item["expected_label"])
        predicted_labels.append(pred_label)

    summary = {
        "mode": mode,
        "dataset_size": len(dataset),
        "answerable_count": answerable_count,
        "unanswerable_count": unanswerable_count,
        "retrieval": compute_retrieval_metrics(ranks, ks=(1, 3, 5)),
        "verification": compute_label_metrics(expected_labels, predicted_labels),
        "latency": {
            "retrieval_p50_ms": percentile(retrieval_ms, 50),
            "retrieval_p95_ms": percentile(retrieval_ms, 95),
            "verification_p50_ms": percentile(verification_ms, 50),
            "verification_p95_ms": percentile(verification_ms, 95),
        },
    }

    markdown = render_markdown_report(summary)
    out_path.write_text(markdown, encoding="utf-8")
    return summary


def compare_retrieval_modes(
    *,
    dataset_path: Path | None = None,
    sample_docs_path: Path | None = None,
    top_k: int = 5,
    vector_store: Any | None = None,
    reranker: Any | None = None,
) -> dict[str, dict[str, float]]:
    """Compare dense, hybrid (BM25+FAISS RRF), and hybrid+rerank on the eval set."""
    from rag_app.core.retrieval import BM25Index, reciprocal_rank_fusion, retrieve_documents

    ds_path = dataset_path or (EVAL_DIR / "dataset.json")
    docs_path = sample_docs_path or (EVAL_DIR / "sample_docs.json")
    dataset = json.loads(ds_path.read_text(encoding="utf-8"))
    chunks = _load_sample_chunks(docs_path)
    answerable = [item for item in dataset if item.get("answerable")]

    results: dict[str, dict[str, float]] = {}

    class _EvalStore:
        def __init__(self, docs: list[Document]):
            self.docs = docs

        def get_version_map(self) -> dict[str, int]:
            return {}

        def similarity_search(self, query: str, top_k: int = 5, latest_only: bool = True, document_versions=None):
            if vector_store is not None:
                return vector_store.similarity_search(query, top_k=top_k)
            return _lexical_retrieve(query, self.docs, top_k=top_k)

    eval_store = _EvalStore(chunks)

    for mode_name in ("dense", "hybrid", "hybrid_rerank"):
        ranks: list[int | None] = []
        latencies: list[float] = []
        for item in answerable:
            t0 = time.perf_counter()
            if mode_name == "hybrid_rerank" and reranker is None and vector_store is None:
                # Fallback deterministic overlap rerank when offline without model weights.
                fused = reciprocal_rank_fusion(
                    [
                        eval_store.similarity_search(item["question"], top_k=top_k * 2),
                        BM25Index(chunks).search(item["question"], top_k=top_k * 2),
                    ],
                    top_k=top_k * 2,
                )
                q_tok = _tokens(item["question"])
                hits = sorted(
                    fused,
                    key=lambda d: len(q_tok & _tokens(d.page_content)),
                    reverse=True,
                )[:top_k]
            else:
                hits = retrieve_documents(
                    item["question"],
                    eval_store,
                    top_k=top_k,
                    mode=mode_name,
                    reranker=reranker,
                )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            hit_rank = None
            for idx, doc in enumerate(hits, start=1):
                if (
                    doc.metadata.get("source") == item.get("expected_source")
                    and doc.metadata.get("page") == item.get("expected_page")
                ):
                    hit_rank = idx
                    break
            ranks.append(hit_rank)

        metrics = compute_retrieval_metrics(ranks, ks=(1, 3, 5))
        metrics["p50_ms"] = percentile(latencies, 50)
        metrics["p95_ms"] = percentile(latencies, 95)
        results[mode_name] = metrics

    return results


def render_comparison_markdown(comparison: dict[str, dict[str, float]]) -> str:
    lines = [
        "## Retrieval Mode Comparison",
        "",
        "| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_name, m in comparison.items():
        lines.append(
            f"| `{mode_name}` | {m['recall@1']:.3f} | {m['recall@3']:.3f} | {m['recall@5']:.3f} | {m['mrr']:.3f} | {m['p50_ms']:.2f} | {m['p95_ms']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG retrieval & verification evaluation.")
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Use 'offline' deterministic baseline or 'live' FAISS + NLI model.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare dense, hybrid, and hybrid+rerank retrieval modes.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "results.md")
    args = parser.parse_args()

    summary = run_evaluation(mode=args.mode, output_path=args.output, top_k=args.top_k)
    report = render_markdown_report(summary)
    if args.compare:
        cmp_results = compare_retrieval_modes(top_k=args.top_k)
        report = report + "\n" + render_comparison_markdown(cmp_results)
        args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved results to: {args.output}")


if __name__ == "__main__":
    main()
