import json
import logging
import re
import threading
import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from rag_app.config import Settings, get_settings
from rag_app.core.generation import _extract_text_content
from rag_app.db.models import ClaimEvidenceRecord, ClaimRecord

logger = logging.getLogger(__name__)

CLAIM_EXTRACTION_PROMPT = """Split the provided answer into short, standalone atomic factual claims.

Rules:
- Each claim must express a single verifiable fact.
- Preserve exact numbers, dates, units, names, and negations from the answer.
- Do NOT invent facts or add commentary.
- Ignore pure citation markers or filler phrases like "Here is the answer:".
- Respond with STRICT JSON matching this schema:
{"claims": ["claim 1", "claim 2"]}"""

_NEGATION_WORDS = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|cannot|can't|won't|wouldn't|shouldn't|couldn't|didn't|doesn't|don't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't)\b",
    re.IGNORECASE,
)

_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z])")

_DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(
        r"\b(?:\d{1,2}\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{1,2},?)?(?:\s+\d{4})?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:19|20)\d{2}\b"),
]

_UNIT_PATTERN = re.compile(
    r"(?<![A-Za-z])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|kg|g|mg|lb|lbs|km|m|cm|mm|mi|ft|in|mw|kw|gw|wh|kwh|mwh|inr|usd|eur|gbp|crore|lakh|million|billion|ms|sec|s|min|hr|hrs|hour|hours|day|days|week|weeks|month|months|year|years|°c|°f)\b",
    re.IGNORECASE,
)


class ExtractedClaims(BaseModel):
    claims: list[str] = Field(default_factory=list)


class FactCheckResult(BaseModel):
    numbers_mismatch: bool = False
    dates_mismatch: bool = False
    units_mismatch: bool = False
    negation_mismatch: bool = False
    details: list[str] = Field(default_factory=list)

    @property
    def has_contradiction(self) -> bool:
        return (
            self.numbers_mismatch
            or self.dates_mismatch
            or self.units_mismatch
            or self.negation_mismatch
        )


def _normalize_number(raw: str) -> str:
    return raw.replace(",", "").strip()


def _extract_dates(text: str) -> set[str]:
    dates: set[str] = set()
    for pat in _DATE_PATTERNS:
        for match in pat.findall(text):
            cleaned = re.sub(r"\s+", " ", match.strip().lower()).rstrip(",")
            if cleaned:
                dates.add(cleaned)
    return dates


def _extract_units(text: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for num, unit in _UNIT_PATTERN.findall(text):
        key = unit.lower().strip()
        found.setdefault(key, set()).add(_normalize_number(num))
    return found


def fact_check_claim(claim_text: str, chunk_text: str) -> FactCheckResult:
    """Deterministically compare numbers, dates, units, and negations."""
    result = FactCheckResult()

    claim_numbers = {_normalize_number(n) for n in _NUMBER_PATTERN.findall(claim_text)}
    chunk_numbers = {_normalize_number(n) for n in _NUMBER_PATTERN.findall(chunk_text)}
    if claim_numbers and not claim_numbers.issubset(chunk_numbers):
        missing = sorted(claim_numbers - chunk_numbers)
        result.numbers_mismatch = True
        result.details.append(f"Number mismatch: {missing} not in evidence")

    claim_dates = _extract_dates(claim_text)
    chunk_dates = _extract_dates(chunk_text)
    if claim_dates and chunk_dates:
        # Compare dates by normalized tokens / substring containment.
        unmatched_dates = [
            d
            for d in sorted(claim_dates)
            if not any(d in cd or cd in d for cd in chunk_dates)
        ]
        if unmatched_dates:
            result.dates_mismatch = True
            result.details.append(f"Date mismatch: {unmatched_dates} not in evidence")

    claim_units = _extract_units(claim_text)
    chunk_units = _extract_units(chunk_text)
    if claim_units:
        for unit, values in claim_units.items():
            if unit in chunk_units and not values.issubset(chunk_units[unit]):
                result.units_mismatch = True
                result.details.append(
                    f"Unit value mismatch for '{unit}': {sorted(values)} vs {sorted(chunk_units[unit])}"
                )

    claim_negated = bool(_NEGATION_WORDS.search(claim_text))
    chunk_negated = bool(_NEGATION_WORDS.search(chunk_text))
    if claim_negated != chunk_negated:
        result.negation_mismatch = True
        result.details.append("Negation polarity mismatch between claim and evidence")

    return result


def _parse_claims_json(raw_text: str) -> list[str]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    parsed = json.loads(text)
    if isinstance(parsed, dict):
        validated = ExtractedClaims.model_validate(parsed)
        return [c.strip() for c in validated.claims if isinstance(c, str) and c.strip()]
    if isinstance(parsed, list):
        return [str(c).strip() for c in parsed if isinstance(c, str) and c.strip()]
    raise ValueError("LLM claim output did not match expected JSON schema.")


_REFUSAL_MARKERS = (
    "i could not find the answer in the provided documents",
    "i could not find any relevant information in the uploaded documents",
)


def _is_refusal_answer(answer_text: str) -> bool:
    normalized = re.sub(r"\s+", " ", answer_text.strip().lower()).rstrip(".")
    return any(marker in normalized for marker in _REFUSAL_MARKERS)


def extract_atomic_claims(answer_text: str, llm: Any) -> list[str]:
    """Split an answer into atomic claims using the LLM with structured JSON output."""
    if not answer_text or not answer_text.strip() or _is_refusal_answer(answer_text):
        return []

    messages = [
        SystemMessage(content=CLAIM_EXTRACTION_PROMPT),
        HumanMessage(content=f"Answer:\n{answer_text.strip()}"),
    ]

    # Single direct JSON call avoids extra round-trips from failed structured-output retries.
    response = llm.invoke(messages)
    raw_text = _extract_text_content(getattr(response, "content", response))
    return _parse_claims_json(raw_text)


class NLIVerifier:
    """Lazy-loading NLI cross-encoder that reads label order from model.config.id2label."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small") -> None:
        self.model_name = model_name
        self._lock = threading.RLock()
        self._tokenizer = None
        self._model = None
        self._label_map: dict[str, int] | None = None

    @staticmethod
    def resolve_label_map(id2label: dict[Any, Any]) -> dict[str, int]:
        """Resolve entailment / contradiction / neutral indices from model.config.id2label."""
        resolved: dict[str, int] = {}
        for idx_raw, label_raw in id2label.items():
            idx = int(idx_raw)
            label = str(label_raw).strip().lower()
            if "entail" in label:
                resolved["entailment"] = idx
            elif "contradict" in label:
                resolved["contradiction"] = idx
            elif "neutral" in label:
                resolved["neutral"] = idx

        missing = {"entailment", "contradiction", "neutral"} - set(resolved.keys())
        if missing:
            raise ValueError(
                f"NLI model id2label {id2label} missing required labels: {sorted(missing)}"
            )
        return resolved

    def _is_render_disabled(self) -> bool:
        import os

        return (
            os.environ.get("RENDER", "").lower() == "true"
            and os.environ.get("NLI_ON_RENDER", "").lower() != "true"
        )

    def _ensure_loaded(self) -> None:
        if self._is_render_disabled():
            raise RuntimeError(
                "Local PyTorch NLI model disabled on low-memory Render instance."
            )

        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            self._model.eval()
            self._label_map = self.resolve_label_map(self._model.config.id2label)

    def score_pair(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Return probabilities for entailment, contradiction, and neutral."""
        return self.score_pairs([(premise, hypothesis)])[0]

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Batch-score (premise, hypothesis) pairs in a single forward pass."""
        import torch

        if not pairs:
            return []

        self._ensure_loaded()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._label_map is not None

        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        inputs = self._tokenizer(
            premises,
            hypotheses,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs_batch = torch.softmax(logits, dim=-1).tolist()

        ent_idx = self._label_map["entailment"]
        con_idx = self._label_map["contradiction"]
        neu_idx = self._label_map["neutral"]
        return [
            {
                "entailment": float(probs[ent_idx]),
                "contradiction": float(probs[con_idx]),
                "neutral": float(probs[neu_idx]),
            }
            for probs in probs_batch
        ]


_nli_verifier: NLIVerifier | None = None


def get_nli_verifier(model_name: str | None = None) -> NLIVerifier:
    global _nli_verifier
    resolved = model_name or get_settings().nli_model
    if _nli_verifier is None or _nli_verifier.model_name != resolved:
        _nli_verifier = NLIVerifier(model_name=resolved)
    return _nli_verifier


def classify_claim_scores(
    nli_scores: dict[str, float],
    fact_check: FactCheckResult,
    *,
    entailment_threshold: float,
    contradiction_threshold: float,
) -> str:
    """Combine NLI probabilities and deterministic fact checks into final status."""
    entailment = nli_scores.get("entailment", 0.0)
    contradiction = nli_scores.get("contradiction", 0.0)

    if contradiction >= contradiction_threshold:
        return "contradicted"

    if fact_check.has_contradiction:
        # Never mark supported when deterministic number/date/unit/negation check fails.
        if contradiction >= 0.25 or entailment >= entailment_threshold:
            return "contradicted"
        return "not_found"

    if entailment >= entailment_threshold:
        return "supported"

    return "not_found"


def _verify_claims_with_llm(
    claim_texts: list[str],
    valid_docs: list[Document],
    llm: Any,
) -> list[dict[str, Any]]:
    """Lightweight claim verifier for low-memory environments (e.g. Render 512MB).

    Checks each claim against retrieved chunks in a single JSON LLM call,
    combined with deterministic number/date/unit/negation fact checks.
    Uses 'contradicted' ONLY when the retrieved text actually says otherwise.
    """
    numbered_chunks = []
    for idx, doc in enumerate(valid_docs):
        meta = dict(doc.metadata or {})
        numbered_chunks.append(
            f"[Chunk {idx} | file={meta.get('source', 'unknown')} | page={meta.get('page', '?')}]\n"
            f"{(doc.page_content or '').strip()}"
        )
    numbered_claims = "\n".join(
        f"[{i}] {c}" for i, c in enumerate(claim_texts)
    )
    prompt = (
        "You are a strict factual claim verifier.\n"
        "For EACH claim, compare it against the retrieved chunks and assign:\n"
        '- "supported": the chunks explicitly support the claim.\n'
        '- "contradicted": the chunks explicitly state something incompatible (different number, date, rule, or negation). Do NOT use contradicted if the claim is merely missing.\n'
        '- "not_found": the chunks do not contain enough information to confirm or contradict the claim.\n\n'
        "Respond with STRICT JSON only:\n"
        '{"results": [{"claim_index": 0, "status": "supported", "chunk_index": 0, "reason": "short reason"}]}'
    )
    messages = [
        SystemMessage(content=prompt),
        HumanMessage(
            content=(
                "Retrieved Chunks:\n"
                + "\n\n".join(numbered_chunks)
                + "\n\nClaims:\n"
                + numbered_claims
            )
        ),
    ]
    response = llm.invoke(messages)
    raw = _extract_text_content(getattr(response, "content", response)).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw)
    data = json.loads(raw)
    items_by_idx: dict[int, dict[str, Any]] = {}
    for entry in (data.get("results") or []):
        if isinstance(entry, dict) and isinstance(entry.get("claim_index"), int):
            items_by_idx[entry["claim_index"]] = entry

    results: list[dict[str, Any]] = []
    for i, claim_text in enumerate(claim_texts):
        entry = items_by_idx.get(i, {})
        raw_status = str(entry.get("status") or "not_found").strip().lower()
        if raw_status not in {"supported", "contradicted", "not_found"}:
            raw_status = "unverified"
        chunk_idx = entry.get("chunk_index")
        if not isinstance(chunk_idx, int) or not (0 <= chunk_idx < len(valid_docs)):
            chunk_idx = 0
        doc = valid_docs[chunk_idx]
        chunk_text = (doc.page_content or "").strip()
        fc = fact_check_claim(claim_text, chunk_text)
        # Never mark supported when deterministic number/date/unit/negation check fails.
        if raw_status == "supported" and fc.has_contradiction:
            raw_status = "contradicted"
        meta = dict(doc.metadata or {})
        reason = str(entry.get("reason") or "").strip()
        notes = list(fc.details)
        if reason:
            notes.append(reason)
        results.append(
            {
                "id": str(uuid.uuid4()),
                "claim_text": claim_text,
                "status": raw_status,
                "score": 1.0 if raw_status in {"supported", "contradicted"} else 0.0,
                "fact_checks": notes,
                "evidence": [
                    {
                        "id": str(uuid.uuid4()),
                        "chunk_id": meta.get("chunk_id"),
                        "document_id": meta.get("document_id"),
                        "source": str(meta.get("source") or "unknown"),
                        "version_number": (
                            int(meta["version_number"])
                            if isinstance(meta.get("version_number"), int)
                            else 1
                        ),
                        "page_number": (
                            meta.get("page") if isinstance(meta.get("page"), int) else None
                        ),
                        "bboxes": (
                            meta.get("bboxes")
                            if isinstance(meta.get("bboxes"), list)
                            else []
                        ),
                        "quote": chunk_text[:300],
                        "score": 1.0 if raw_status in {"supported", "contradicted"} else 0.0,
                        "section_heading": meta.get("section_heading"),
                    }
                ],
            }
        )
    return results


def verify_claims(
    *,
    answer_id: str | None,
    answer_text: str,
    retrieved_docs: list[Document],
    llm: Any,
    settings: Settings | None = None,
    nli_verifier: Any | None = None,
    db: Session | None = None,
) -> list[dict[str, Any]]:
    """Extract atomic claims, verify each against retrieved chunks, and persist results.

    On ANY failure, returns status='unverified' (never 'supported').
    """
    active_settings = settings or get_settings()
    if not active_settings.verification_enabled:
        return []

    if not answer_text or not answer_text.strip():
        return []

    try:
        claim_texts = extract_atomic_claims(answer_text, llm)
    except Exception as exc:
        logger.warning("Claim extraction failed: %s", exc)
        unverified_item = {
            "id": str(uuid.uuid4()),
            "claim_text": answer_text.strip(),
            "status": "unverified",
            "score": None,
            "fact_checks": [],
            "evidence": [],
        }
        _persist_verified_claims(db, answer_id, [unverified_item])
        return [unverified_item]

    if not claim_texts:
        return []

    verifier = nli_verifier or get_nli_verifier(active_settings.nli_model)
    entail_thresh = active_settings.nli_entailment_threshold
    contra_thresh = active_settings.nli_contradiction_threshold

    # On low-memory Render (when local PyTorch NLI is disabled), use Gemini + deterministic checks.
    if (
        nli_verifier is None
        and hasattr(verifier, "_is_render_disabled")
        and verifier._is_render_disabled()
    ):
        valid_docs = [doc for doc in retrieved_docs if (doc.page_content or "").strip()]
        if valid_docs:
            try:
                verified_results = _verify_claims_with_llm(claim_texts, valid_docs, llm)
                _persist_verified_claims(db, answer_id, verified_results)
                return verified_results
            except Exception as exc:
                logger.warning("LLM claim verification fallback failed: %s", exc)

    verified_results: list[dict[str, Any]] = []

    for claim_text in claim_texts:
        claim_id = str(uuid.uuid4())
        if not retrieved_docs:
            verified_results.append(
                {
                    "id": claim_id,
                    "claim_text": claim_text,
                    "status": "not_found",
                    "score": 0.0,
                    "fact_checks": [],
                    "evidence": [],
                }
            )
            continue

        try:
            best_status = "not_found"
            best_score = -1.0
            best_evidence: list[dict[str, Any]] = []
            best_fact_notes: list[str] = []

            valid_docs = [
                doc for doc in retrieved_docs if (doc.page_content or "").strip()
            ]
            if not valid_docs:
                verified_results.append(
                    {
                        "id": claim_id,
                        "claim_text": claim_text,
                        "status": "not_found",
                        "score": 0.0,
                        "fact_checks": [],
                        "evidence": [],
                    }
                )
                continue

            if hasattr(verifier, "score_pairs"):
                all_scores = verifier.score_pairs(
                    [(doc.page_content.strip(), claim_text) for doc in valid_docs]
                )
            else:
                all_scores = [
                    verifier.score_pair(
                        premise=doc.page_content.strip(), hypothesis=claim_text
                    )
                    for doc in valid_docs
                ]

            for doc, scores in zip(valid_docs, all_scores):
                chunk_text = doc.page_content.strip()
                fact_check = fact_check_claim(claim_text, chunk_text)
                status = classify_claim_scores(
                    scores,
                    fact_check,
                    entailment_threshold=entail_thresh,
                    contradiction_threshold=contra_thresh,
                )

                meta = dict(doc.metadata or {})
                ev_score = (
                    scores["contradiction"]
                    if status == "contradicted"
                    else scores["entailment"]
                )
                evidence_item = {
                    "id": str(uuid.uuid4()),
                    "chunk_id": meta.get("chunk_id"),
                    "document_id": meta.get("document_id"),
                    "source": str(meta.get("source") or "unknown"),
                    "version_number": (
                        int(meta["version_number"])
                        if isinstance(meta.get("version_number"), int)
                        else 1
                    ),
                    "page_number": (
                        meta.get("page") if isinstance(meta.get("page"), int) else None
                    ),
                    "bboxes": meta.get("bboxes") if isinstance(meta.get("bboxes"), list) else [],
                    "quote": chunk_text[:300],
                    "score": round(ev_score, 4),
                    "section_heading": meta.get("section_heading"),
                }

                # Priority: contradicted > supported > not_found, then highest score.
                priority = {"contradicted": 3, "supported": 2, "not_found": 1}
                best_priority = priority.get(best_status, 0)
                cur_priority = priority.get(status, 0)

                if (cur_priority > best_priority) or (
                    cur_priority == best_priority and ev_score > best_score
                ):
                    best_status = status
                    best_score = ev_score
                    best_evidence = [evidence_item]
                    best_fact_notes = fact_check.details

            verified_results.append(
                {
                    "id": claim_id,
                    "claim_text": claim_text,
                    "status": best_status,
                    "score": round(max(best_score, 0.0), 4),
                    "fact_checks": best_fact_notes,
                    "evidence": best_evidence,
                }
            )
        except Exception as exc:
            logger.warning("Claim verification failed for claim '%s': %s", claim_text, exc)
            # Fail-safe: keep status='unverified' (never 'supported'), but still attach
            # the best matching retrieved chunk so clicking the claim opens its PDF page.
            fallback_evidence: list[dict[str, Any]] = []
            c_tokens = {w for w in re.findall(r"[a-z0-9]+", claim_text.lower()) if len(w) >= 2}
            best_doc = None
            best_overlap = -1.0
            for doc in retrieved_docs:
                text = (doc.page_content or "").strip()
                if not text:
                    continue
                d_tokens = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2}
                overlap = (len(c_tokens & d_tokens) / len(c_tokens)) if c_tokens else 0.0
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_doc = doc
            if best_doc is not None:
                meta = dict(best_doc.metadata or {})
                fallback_evidence.append(
                    {
                        "id": str(uuid.uuid4()),
                        "chunk_id": meta.get("chunk_id"),
                        "document_id": meta.get("document_id"),
                        "source": str(meta.get("source") or "unknown"),
                        "version_number": (
                            int(meta["version_number"])
                            if isinstance(meta.get("version_number"), int)
                            else 1
                        ),
                        "page_number": (
                            meta.get("page") if isinstance(meta.get("page"), int) else None
                        ),
                        "bboxes": (
                            meta.get("bboxes")
                            if isinstance(meta.get("bboxes"), list)
                            else []
                        ),
                        "quote": (best_doc.page_content or "").strip()[:300],
                        "score": round(max(best_overlap, 0.0), 4),
                        "section_heading": meta.get("section_heading"),
                    }
                )
            verified_results.append(
                {
                    "id": claim_id,
                    "claim_text": claim_text,
                    "status": "unverified",
                    "score": None,
                    "fact_checks": [f"Verification error: {type(exc).__name__}"],
                    "evidence": fallback_evidence,
                }
            )

    _persist_verified_claims(db, answer_id, verified_results)
    return verified_results


def _persist_verified_claims(
    db: Session | None,
    answer_id: str | None,
    verified_results: list[dict[str, Any]],
) -> None:
    if db is None or not answer_id:
        return

    try:
        for item in verified_results:
            claim_row = ClaimRecord(
                id=item["id"],
                answer_id=answer_id,
                claim_text=item["claim_text"],
                status=item["status"],
            )
            db.add(claim_row)
            db.flush()

            for ev in item.get("evidence") or []:
                db.add(
                    ClaimEvidenceRecord(
                        id=ev["id"],
                        claim_id=claim_row.id,
                        chunk_id=ev.get("chunk_id"),
                        document_id=ev.get("document_id"),
                        version_number=ev.get("version_number"),
                        page_number=ev.get("page_number"),
                        bboxes_json=json.dumps(ev.get("bboxes") or []),
                        quote=ev.get("quote"),
                        score=ev.get("score"),
                    )
                )
        db.commit()
    except Exception as exc:
        logger.warning("Failed to persist verified claims: %s", exc)
        db.rollback()
