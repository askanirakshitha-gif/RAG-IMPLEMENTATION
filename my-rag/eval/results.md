# RAG Evaluation Results (`mode=offline`)

- **Dataset size:** 54 items (42 answerable, 12 unanswerable)
- **Human review:** All labels in `eval/dataset.json` are flagged `needs_human_review: true`.

## Retrieval Metrics

| Metric | Score |
| --- | ---: |
| Recall@1 | 0.929 |
| Recall@3 | 1.000 |
| Recall@5 | 1.000 |
| MRR | 0.964 |

## Verification Metrics (Per Label)

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `supported` | 0.833 | 0.500 | 0.625 | 20 |
| `contradicted` | 0.645 | 0.909 | 0.755 | 22 |
| `not_found` | 1.000 | 0.917 | 0.957 | 12 |

## Latency (ms)

| Stage | p50 (ms) | p95 (ms) |
| --- | ---: | ---: |
| Retrieval | 0.06 | 0.10 |
| Verification | 0.10 | 0.13 |

## Retrieval Mode Comparison

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.929 | 1.000 | 1.000 | 0.964 | 0.06 | 0.07 |
| `hybrid` | 0.929 | 1.000 | 1.000 | 0.964 | 0.22 | 0.38 |
| `hybrid_rerank` | 0.929 | 1.000 | 1.000 | 0.964 | 0.45 | 0.48 |
