import json
import sys
from pathlib import Path

MY_RAG_DIR = Path(__file__).resolve().parent.parent
if str(MY_RAG_DIR) not in sys.path:
    sys.path.insert(0, str(MY_RAG_DIR))

from eval.run_eval import (
    compute_label_metrics,
    compute_retrieval_metrics,
    percentile,
    run_evaluation,
)


def test_eval_dataset_has_50_plus_items_and_required_categories():
    dataset_path = MY_RAG_DIR / "eval" / "dataset.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(dataset) >= 50

    categories = {item["category"] for item in dataset}
    assert {"supported", "changed_number", "negation", "unanswerable"}.issubset(categories)
    assert all(item.get("needs_human_review") is True for item in dataset)
    assert all(item["expected_label"] in {"supported", "contradicted", "not_found"} for item in dataset)


def test_metric_helpers_are_exact():
    retrieval = compute_retrieval_metrics([1, 2, 5, None], ks=(1, 3, 5))
    assert retrieval["recall@1"] == 0.25
    assert retrieval["recall@3"] == 0.5
    assert retrieval["recall@5"] == 0.75
    assert round(retrieval["mrr"], 4) == round((1.0 + 0.5 + 0.2 + 0.0) / 4, 4)

    labels = compute_label_metrics(
        expected=["supported", "supported", "contradicted", "not_found"],
        predicted=["supported", "contradicted", "contradicted", "not_found"],
    )
    assert labels["supported"]["precision"] == 1.0
    assert labels["supported"]["recall"] == 0.5
    assert labels["contradicted"]["precision"] == 0.5
    assert labels["contradicted"]["recall"] == 1.0
    assert labels["not_found"]["f1"] == 1.0

    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0


def test_run_evaluation_offline_writes_markdown_table(tmp_path: Path):
    out_file = tmp_path / "results.md"
    summary = run_evaluation(mode="offline", output_path=out_file)
    assert summary["dataset_size"] >= 50
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "| Recall@1 |" in content
    assert "| MRR |" in content
    assert "| `supported` |" in content
    assert "| `contradicted` |" in content
    assert "| `not_found` |" in content
    assert "| Retrieval |" in content
    assert "| Verification |" in content
