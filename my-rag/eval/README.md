# Evaluation Suite (`eval/`)

Contains a 54-item labelled evaluation dataset over 3 sample PDF documents (`academic_policy.pdf`, `project_kaveri.pdf`, `engineering_handbook.pdf`):
- **20** `supported` factual questions/claims
- **12** `changed_number` contradictions
- **10** `negation` contradictions
- **12** `unanswerable` / `not_found` questions/claims

> **Review note:** Every entry in `dataset.json` has `"needs_human_review": true`. Please review and adjust the labels by hand before treating them as final ground truth.

## Run

From `my-rag/`:

```powershell
# Fast offline baseline (lexical + deterministic fact checks)
.\.venv\Scripts\python.exe eval/run_eval.py --mode offline

# Full live evaluation (FAISS embeddings + cross-encoder/nli-deberta-v3-small)
.\.venv\Scripts\python.exe eval/run_eval.py --mode live
```

Results are saved as a Markdown table in `eval/results.md`.
