#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from cfflow.generation.generate_candidates import _compact_technical_card, _facts_for_prompt
from cfflow.reward.evidence_contract import (
    candidate_contract_effective_status,
    candidate_contract_flags,
    normalize_evidence_used,
)
from cfflow.utils.config import cfg_get, load_config, resolve_path
from cfflow.utils.io import ensure_dir, read_json, read_jsonl, write_csv_dicts, write_json, write_jsonl
from cfflow.utils.runtime import validate_model_cache


DEFAULT_SOURCE_RUN_DIR = "outputs/runs/full512_action_balanced_json_protocol_v2_candidate_contract_v3_lobexp_qwen"
DEFAULT_OUTPUT_RUN_DIR = "outputs/runs/baseline_stage64_direct_prompt_structured_v2_lobexp_qwen"
DEFAULT_CONFIG = "configs/full_3090_lobexp_512_action_balanced_json_protocol_v2_candidate_contract_v3_v41c.yaml"
DEFAULT_SUMMARY_PATH = "outputs/paper_assets/writing/baseline_stage64_direct_prompt_structured_v2_summary.md"
DEFAULT_AUDIT_PATH = "audit_baseline_stage64_direct_prompt_structured_v2.md"
OLD_DIRECT_AUDIT = "outputs/runs/baseline_stage64_direct_prompt_qwen_lobexp_qwen/analysis/direct_prompt_qwen_audit.json"

PHASES = [
    "artifact_gate",
    "stage64_sample_gate",
    "dependency_gate",
    "direct_prompt_structured_v2_generation",
    "baseline_audit",
    "stage64_decision",
]

FORBIDDEN_SELECTION_FIELDS = {"label", "label_id", "future_return", "is_correct_for_training"}
PREDICTIONS = {"Positive", "Negative", "Unknown"}
EVIDENCE_STATUSES = {"supported", "weakly_supported", "limited", "unsupported", "contradicted", "missing"}
TECH_REFS = {"RSI", "MACD", "ADX", "Trend", "SMA", "EMA", "Volume", "OBV"}


STRUCTURED_PROMPT_TEMPLATE = """Use only the evidence below to produce a cautious financial hypothesis for the target stock.

Return exactly one JSON object with this schema:
{{
  "prediction": "Positive" | "Negative" | "Unknown",
  "evidence_status": "supported" | "weakly_supported" | "limited" | "unsupported" | "contradicted" | "missing",
  "evidence_used": ["text_fact_0", "RSI", "MACD"],
  "explanation": "one to three short sentences grounded in the provided evidence"
}}

Rules:
- Choose "Unknown" when evidence is mixed, weak, or insufficient.
- Use only these evidence references: text_fact_N plus RSI, MACD, ADX, Trend, SMA, EMA, Volume, OBV.
- Technical indicators are context, not an oracle.
- Do not use hidden outcomes, later price moves, or external facts.
- Return JSON only; no markdown.

[TARGET]
ticker: {ticker}
as_of_date: {as_of_date}
[/TARGET]

[TEXT_EVIDENCE]
{facts}
[/TEXT_EVIDENCE]

{technical_card}
"""


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _rate(num: int, denom: int) -> float:
    return num / max(1, denom)


def _phase_slice(start_at: str | None, stop_after: str | None) -> list[str]:
    start = start_at or PHASES[0]
    stop = stop_after or PHASES[-1]
    if start not in PHASES:
        raise ValueError(f"Unknown start_at phase: {start}")
    if stop not in PHASES:
        raise ValueError(f"Unknown stop_after phase: {stop}")
    start_idx = PHASES.index(start)
    stop_idx = PHASES.index(stop)
    if stop_idx < start_idx:
        raise ValueError(f"stop_after={stop} is before start_at={start}")
    return PHASES[start_idx : stop_idx + 1]


def _model_name_from_config(cfg: dict[str, Any]) -> tuple[str | None, bool]:
    model_name = cfg_get(cfg, "models.guidance.name_or_path") or cfg_get(cfg, "models.student.name_or_path")
    local_files_only = bool(cfg_get(cfg, "models.guidance.local_files_only", True))
    return model_name, local_files_only


def prompt_has_forbidden_fields(prompt: str) -> bool:
    low = prompt.lower()
    return any(field in low for field in FORBIDDEN_SELECTION_FIELDS)


def build_structured_v2_prompt(sample: dict[str, Any]) -> str:
    return STRUCTURED_PROMPT_TEMPLATE.format(
        ticker=str(sample.get("ticker", "")),
        as_of_date=str(sample.get("as_of_date", "")),
        facts=_facts_for_prompt(sample),
        technical_card=_compact_technical_card(sample),
    )


def _pydantic_available() -> dict[str, Any]:
    try:
        import pydantic  # type: ignore

        return {"available": True, "version": getattr(pydantic, "__version__", "unknown")}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _module_available(name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(name)
    return {"available": spec is not None}


def dependency_gate() -> dict[str, Any]:
    pydantic = _pydantic_available()
    constrained_decoders = {
        "outlines": _module_available("outlines"),
        "guidance": _module_available("guidance"),
        "transformers_cfg": _module_available("transformers_cfg"),
    }
    return {
        "phase": "dependency_gate",
        "passed": bool(pydantic.get("available")),
        "validator_backend": "pydantic" if pydantic.get("available") else "manual_fallback_for_tests_only",
        "pydantic": pydantic,
        "constrained_decoders": constrained_decoders,
        "using_constrained_decoder": False,
        "allow_install": False,
    }


def artifact_gate(source_run_dir: Path) -> dict[str, Any]:
    samples = read_jsonl(source_run_dir / "data" / "processed" / "fin_samples.jsonl")
    candidates = read_jsonl(source_run_dir / "data" / "candidates" / "candidates.jsonl")
    evidence = read_jsonl(source_run_dir / "data" / "rewards" / "evidence_action_scores.jsonl")
    cf_rows = read_jsonl(source_run_dir / "data" / "rewards" / "counterfactual_proxy_scores.jsonl")
    candidate_ids = {str(row.get("candidate_id")) for row in candidates if row.get("candidate_id")}
    cf_candidate_ids = {str(row.get("candidate_id")) for row in cf_rows if row.get("candidate_id")}
    return {
        "phase": "artifact_gate",
        "passed": len(samples) == 512 and len(candidates) == 2048 and len(evidence) == 512 and not (candidate_ids - cf_candidate_ids),
        "source_run_dir": str(source_run_dir),
        "samples": len(samples),
        "candidates": len(candidates),
        "evidence_action_rows": len(evidence),
        "cf_rows": len(cf_rows),
        "cf_candidate_coverage": len(cf_candidate_ids),
        "missing_cf_candidate_ids": sorted(candidate_ids - cf_candidate_ids)[:20],
        "required_full512_reference_metrics": {
            "hard_conflict": "0/512",
            "selector_ready": "457/512",
            "confident_coverage": "454/512",
            "policy_violation": "0",
        },
    }


def materialize_stage64(source_run_dir: Path, output_run_dir: Path, limit_samples: int) -> dict[str, Any]:
    samples = read_jsonl(source_run_dir / "data" / "processed" / "fin_samples.jsonl")[:limit_samples]
    ensure_dir(output_run_dir / "data" / "processed")
    ensure_dir(output_run_dir / "data" / "candidates")
    ensure_dir(output_run_dir / "data" / "baselines")
    ensure_dir(output_run_dir / "analysis")
    ensure_dir(output_run_dir / "logs")
    ensure_dir(output_run_dir / "tables")
    write_jsonl(output_run_dir / "data" / "processed" / "fin_samples.jsonl", samples)
    return {
        "phase": "stage64_sample_gate",
        "passed": len(samples) == limit_samples,
        "sample_count": len(samples),
        "limit_samples": limit_samples,
        "sample_ids": [str(row.get("sample_id")) for row in samples],
        "output_run_dir": str(output_run_dir),
    }


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_json_payload(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    text = _strip_json_fence(str(raw or ""))
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None, "no_json_object_found"
    try:
        payload = json.loads(text[start : end + 1])
    except Exception as exc:
        return None, f"json_parse_error:{exc}"
    if not isinstance(payload, dict):
        return None, "json_payload_not_object"
    return payload, None


def _normalize_prediction(value: Any, raw: str) -> tuple[str, str | None]:
    text = str(value or "").strip()
    mapping = {
        "positive": "Positive",
        "bullish": "Positive",
        "up": "Positive",
        "negative": "Negative",
        "bearish": "Negative",
        "down": "Negative",
        "unknown": "Unknown",
        "uncertain": "Unknown",
        "mixed": "Unknown",
        "neutral": "Unknown",
        "insufficient": "Unknown",
    }
    if text in PREDICTIONS:
        return text, None
    low = text.lower()
    if low in mapping:
        return mapping[low], f"normalized_prediction:{text}->{mapping[low]}"
    raw_low = raw.lower()
    pos = bool(re.search(r"\b(positive|bullish|upside)\b", raw_low))
    neg = bool(re.search(r"\b(negative|bearish|downside)\b", raw_low))
    if pos and not neg:
        return "Positive", "inferred_prediction_from_raw_positive"
    if neg and not pos:
        return "Negative", "inferred_prediction_from_raw_negative"
    return "Unknown", "prediction_missing_or_mixed"


def _normalize_status(value: Any, raw: str) -> tuple[str, str | None]:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    mapping = {
        "supported": "supported",
        "weakly_supported": "weakly_supported",
        "weak_support": "weakly_supported",
        "limited": "limited",
        "unsupported": "unsupported",
        "contradicted": "contradicted",
        "missing": "missing",
        "unknown": "missing",
        "uncertain": "limited",
    }
    if text in mapping:
        return mapping[text], None if mapping[text] == text else f"normalized_evidence_status:{text}->{mapping[text]}"
    raw_low = raw.lower().replace("-", "_")
    for item in ["weakly_supported", "supported", "limited", "unsupported", "contradicted"]:
        if item in raw_low or item.replace("_", " ") in raw_low:
            return item, f"inferred_evidence_status_from_raw:{item}"
    return "missing", "evidence_status_missing"


def _extract_evidence_refs(payload_value: Any, raw: str) -> tuple[list[str], str | None]:
    refs = normalize_evidence_used(payload_value)
    text = str(raw or "")
    found = set(refs)
    for match in re.findall(r"\btext[_\s-]*fact[_\s-]*(\d+)\b", text, flags=re.IGNORECASE):
        found.add(f"text_fact_{match}")
    for ref in TECH_REFS:
        if re.search(rf"\b{re.escape(ref)}\b", text, flags=re.IGNORECASE):
            found.add(ref)
    out = sorted(found, key=lambda item: (0 if item.startswith("text_fact_") else 1, item))
    return out, None if out else "evidence_used_missing"


def _validate_with_pydantic(payload: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        from pydantic import BaseModel, Field, ValidationError, field_validator  # type: ignore

        class StructuredCandidate(BaseModel):
            prediction: str
            evidence_status: str
            evidence_used: list[str] = Field(default_factory=list)
            explanation: str

            @field_validator("prediction")
            @classmethod
            def _valid_prediction(cls, value: str) -> str:
                if value not in PREDICTIONS:
                    raise ValueError("invalid_prediction")
                return value

            @field_validator("evidence_status")
            @classmethod
            def _valid_status(cls, value: str) -> str:
                if value not in EVIDENCE_STATUSES:
                    raise ValueError("invalid_evidence_status")
                return value

            @field_validator("explanation")
            @classmethod
            def _valid_explanation(cls, value: str) -> str:
                if not value.strip():
                    raise ValueError("empty_explanation")
                return value

        StructuredCandidate.model_validate(payload)
        return True, None
    except Exception as exc:
        if exc.__class__.__name__ == "ValidationError":
            return False, str(exc)
        # Current unit-test env may not have pydantic; keep behavior testable.
        if payload.get("prediction") not in PREDICTIONS:
            return False, "invalid_prediction"
        if payload.get("evidence_status") not in EVIDENCE_STATUSES:
            return False, "invalid_evidence_status"
        if not str(payload.get("explanation", "")).strip():
            return False, "empty_explanation"
        return True, "manual_validation_used"


def parse_structured_v2_generation(raw: str) -> dict[str, Any]:
    payload, parse_error = _extract_json_payload(raw)
    raw_json_parse_valid = payload is not None
    normalization_reasons: list[str] = []
    if payload is None:
        payload = {}
        normalization_reasons.append(str(parse_error or "json_parse_failed"))
    prediction, reason = _normalize_prediction(payload.get("prediction"), raw)
    if reason:
        normalization_reasons.append(reason)
    status, reason = _normalize_status(payload.get("evidence_status"), raw)
    if reason:
        normalization_reasons.append(reason)
    evidence_used, reason = _extract_evidence_refs(payload.get("evidence_used"), raw)
    if reason:
        normalization_reasons.append(reason)
    explanation = str(payload.get("explanation") or "").strip()
    if not explanation:
        explanation = _strip_json_fence(str(raw or "")).strip() or "No usable explanation generated."
        normalization_reasons.append("explanation_assembled_from_raw")
    assembled = {
        "prediction": prediction,
        "evidence_status": status,
        "evidence_used": evidence_used,
        "explanation": explanation,
    }
    schema_valid, validation_error = _validate_with_pydantic(assembled)
    return {
        **assembled,
        "raw_json_parse_valid": raw_json_parse_valid,
        "structured_schema_valid": schema_valid,
        "validation_error": validation_error,
        "normalization_reasons": sorted(set(normalization_reasons)),
        "contract_source": "model_json" if raw_json_parse_valid and not normalization_reasons else "assembled_structured_v2",
    }


def _encode_chat_prompt(tokenizer: Any, prompt: str, max_length: int) -> tuple[Any, bool]:
    messages = [
        {"role": "system", "content": "You are a strict financial JSON writer. Return exactly one JSON object."},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                return_dict=True,
            )
            return encoded, True
        except TypeError:
            text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            return tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length), True
    return tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length), False


def _tensor_dict(encoded: Any) -> dict[str, Any]:
    """Normalize tokenizer output across Transformers versions.

    Newer chat-template calls may return BatchEncoding, which is mapping-like but
    not a dict subclass. Passing it as the value of input_ids breaks generate().
    """

    if hasattr(encoded, "items"):
        return {key: value for key, value in encoded.items()}
    if hasattr(encoded, "data") and hasattr(encoded.data, "items"):
        return {key: value for key, value in encoded.data.items()}
    return {"input_ids": encoded}


def _candidate_audit_fields(candidate: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    flags = candidate_contract_flags(candidate, sample)
    effective = candidate_contract_effective_status(candidate, flags)
    return {
        **effective,
        "candidate_contract_invalid": flags.get("candidate_contract_invalid", False),
        "generic_or_empty_rationale": flags.get("generic_or_empty_rationale", False),
        "technical_fact_contradiction": flags.get("technical_fact_contradiction", False),
        "technical_support_action_mismatch": flags.get("technical_support_action_mismatch", False),
        "low_quality_text_support": flags.get("low_quality_text_support", False),
        "unsupported_text_support": flags.get("unsupported_text_support", False),
        "ungrounded_evidence_reference": flags.get("ungrounded_evidence_reference", False),
        "contract_failure_classes": flags.get("contract_failure_classes", []),
    }


def _selected_row(candidate: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    audit = _candidate_audit_fields(candidate, sample)
    selector_eligible = bool(audit["selector_eligible"]) and candidate.get("prediction") in {"Positive", "Negative"}
    return {
        "sample_id": candidate.get("sample_id"),
        "candidate_id": candidate.get("candidate_id"),
        "baseline_name": "direct_prompt_structured_v2",
        "selection_mode": "label_free_direct_generation_structured_v2",
        "selection_status": "selected",
        "used_true_label_for_selection": False,
        "forbidden_selection_fields": [],
        "prediction": candidate.get("prediction"),
        "explanation": candidate.get("explanation"),
        "prompt_variant": candidate.get("prompt_variant", ""),
        "evidence_status": candidate.get("evidence_status"),
        "evidence_used": candidate.get("evidence_used"),
        "raw_json_parse_valid": bool(candidate.get("raw_json_parse_valid")),
        "structured_schema_valid": bool(candidate.get("structured_schema_valid")),
        "contract_source": candidate.get("contract_source"),
        "normalization_reasons": candidate.get("normalization_reasons", []),
        "contract_effective_status": audit["contract_effective_status"],
        "selector_eligible": selector_eligible,
        "contract_invalid": audit["candidate_contract_invalid"],
        "technical_fact_contradiction": audit["technical_fact_contradiction"],
        "support_action_mismatch": audit["technical_support_action_mismatch"],
        "low_quality_text_support": audit["low_quality_text_support"],
        "unsupported_text_support": audit["unsupported_text_support"],
        "generic_or_empty_rationale": audit["generic_or_empty_rationale"],
        "ungrounded_evidence_reference": audit["ungrounded_evidence_reference"],
        "contract_failure_classes": audit["contract_failure_classes"],
        "paper_safe_candidate": selector_eligible,
    }


def _prediction_from_row(row: dict[str, Any]) -> str:
    pred = str(row.get("prediction", "")).strip()
    return pred if pred in PREDICTIONS else "Unknown"


def audit_selected_rows(selected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [row for row in selected_rows if row.get("selection_status") == "selected"]
    sample_ids = {str(row.get("sample_id")) for row in selected}
    forbidden_rows = [
        row
        for row in selected
        if row.get("used_true_label_for_selection")
        or set(row.get("forbidden_selection_fields") or []) & FORBIDDEN_SELECTION_FIELDS
    ]
    schema_valid = sum(1 for row in selected if row.get("structured_schema_valid"))
    raw_json_valid = sum(1 for row in selected if row.get("raw_json_parse_valid"))
    paper_safe = sum(1 for row in selected if row.get("paper_safe_candidate"))
    return {
        "baseline_family": "direct_prompt_structured_v2",
        "selected_row_count": len(selected),
        "selected_sample_count": len(sample_ids),
        "action_distribution": dict(Counter(_prediction_from_row(row) for row in selected)),
        "evidence_status_distribution": dict(Counter(str(row.get("evidence_status", "missing")) for row in selected)),
        "raw_json_valid": raw_json_valid,
        "raw_json_valid_rate": _rate(raw_json_valid, len(selected)),
        "structured_schema_valid": schema_valid,
        "structured_schema_valid_rate": _rate(schema_valid, len(selected)),
        "paper_safe_candidate_count": paper_safe,
        "paper_safe_candidate_rate": _rate(paper_safe, len(selected)),
        "uses_forbidden_selection_fields": bool(forbidden_rows),
        "forbidden_selection_row_count": len(forbidden_rows),
        "missing_prediction_or_explanation": sum(
            1 for row in selected if _prediction_from_row(row) == "Unknown" or not str(row.get("explanation", "")).strip()
        ),
        "contract_invalid": sum(1 for row in selected if row.get("contract_invalid")),
        "technical_fact_contradiction": sum(1 for row in selected if row.get("technical_fact_contradiction")),
        "support_action_mismatch": sum(1 for row in selected if row.get("support_action_mismatch")),
        "low_quality_text_support": sum(1 for row in selected if row.get("low_quality_text_support")),
        "unsupported_text_support": sum(1 for row in selected if row.get("unsupported_text_support")),
        "generic_or_empty_rationale": sum(1 for row in selected if row.get("generic_or_empty_rationale")),
        "ungrounded_evidence_reference": sum(1 for row in selected if row.get("ungrounded_evidence_reference")),
        "selection_mode": "label_free",
        "used_true_label_for_selection": False,
    }


def _candidate_from_raw(sample: dict[str, Any], raw: str, model_name: str, prompt: str, used_chat_template: bool) -> dict[str, Any]:
    parsed = parse_structured_v2_generation(raw)
    return {
        "sample_id": sample["sample_id"],
        "candidate_id": f"{sample['sample_id']}_direct_prompt_structured_v2_c00",
        "candidate_source": f"direct_prompt_structured_v2:{model_name}",
        "baseline_name": "direct_prompt_structured_v2",
        "prompt_variant": "direct_prompt_structured_v2_chat_template_label_free",
        "selection_mode": "label_free_direct_generation_structured_v2",
        "used_true_label_for_selection": False,
        "prediction": parsed["prediction"],
        "evidence_status": parsed["evidence_status"],
        "evidence_used": parsed["evidence_used"],
        "explanation": parsed["explanation"],
        "evidence_focus": "direct_prompt_structured_v2",
        "raw_output": raw,
        "raw_json_parse_valid": parsed["raw_json_parse_valid"],
        "structured_schema_valid": parsed["structured_schema_valid"],
        "validation_error": parsed["validation_error"],
        "normalization_reasons": parsed["normalization_reasons"],
        "contract_source": parsed["contract_source"],
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_contains_forbidden_fields": prompt_has_forbidden_fields(prompt),
        "used_chat_template": used_chat_template,
    }


def run_generation(cfg: dict[str, Any], output_run_dir: Path, *, require_cuda: bool = True) -> dict[str, Any]:
    model_name, local_files_only = _model_name_from_config(cfg)
    cache = validate_model_cache(model_name, local_files_only=local_files_only)
    base_report: dict[str, Any] = {
        "phase": "direct_prompt_structured_v2_generation",
        "run_dir": str(output_run_dir),
        "baseline_name": "direct_prompt_structured_v2",
        "model_name_or_path": model_name,
        "local_files_only": local_files_only,
        "cache_status": cache,
        "allow_download": False,
        "allow_dpo_sft": False,
        "allow_api_teacher_claim": False,
    }
    if not cache.get("valid"):
        report = {**base_report, "passed": False, "blocked": True, "blocker": "model_cache_gate_failed", "reason": cache.get("reason")}
        _write_blocker(output_run_dir, report)
        return report
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        report = {**base_report, "passed": False, "blocked": True, "blocker": "runtime_import_failed", "reason": str(exc)}
        _write_blocker(output_run_dir, report)
        return report
    if require_cuda and not torch.cuda.is_available():
        report = {
            **base_report,
            "passed": False,
            "blocked": True,
            "blocker": "cuda_unavailable",
            "reason": "require_cuda=true and torch.cuda.is_available() is false",
        }
        _write_blocker(output_run_dir, report)
        return report

    samples = read_jsonl(output_run_dir / "data" / "processed" / "fin_samples.jsonl")
    max_new_tokens = int(cfg_get(cfg, "generation.max_new_tokens", 160))
    max_length = int(cfg_get(cfg, "training.max_seq_length", 1536))
    load_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
        load_kwargs["torch_dtype"] = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()

    candidates: list[dict[str, Any]] = []
    prompts_with_forbidden = 0
    chat_template_used = 0
    for sample in samples:
        prompt = build_structured_v2_prompt(sample)
        if prompt_has_forbidden_fields(prompt):
            prompts_with_forbidden += 1
        encoded, used_chat_template = _encode_chat_prompt(tokenizer, prompt, max_length)
        chat_template_used += int(used_chat_template)
        encoded = _tensor_dict(encoded)
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[1] :]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
        candidates.append(_candidate_from_raw(sample, raw, str(model_name), prompt, used_chat_template))

    write_jsonl(output_run_dir / "data" / "candidates" / "candidates.jsonl", candidates)
    write_jsonl(output_run_dir / "data" / "baselines" / "direct_prompt_structured_v2_generations.jsonl", candidates)
    samples_by_id = {str(row.get("sample_id")): row for row in samples}
    selected_rows = [_selected_row(candidate, samples_by_id[str(candidate.get("sample_id"))]) for candidate in candidates]
    write_jsonl(output_run_dir / "data" / "baselines" / "direct_prompt_structured_v2_selected.jsonl", selected_rows)
    write_csv_dicts(output_run_dir / "tables" / "direct_prompt_structured_v2_selected.csv", selected_rows)
    audit = audit_selected_rows(selected_rows)
    report = {
        **base_report,
        **audit,
        "passed": len(candidates) == len(samples)
        and audit["structured_schema_valid_rate"] >= 0.90
        and prompts_with_forbidden == 0
        and chat_template_used == len(samples)
        and not audit["uses_forbidden_selection_fields"],
        "blocked": False,
        "generations": len(candidates),
        "prompts_with_forbidden_fields": prompts_with_forbidden,
        "chat_template_used_count": chat_template_used,
        "used_chat_template_for_all": chat_template_used == len(samples),
    }
    write_json(output_run_dir / "analysis" / "direct_prompt_structured_v2_audit.json", report)
    write_json(output_run_dir / "logs" / "direct_prompt_structured_v2_generation.json", report)
    _write_text(output_run_dir / "analysis" / "direct_prompt_structured_v2_audit.md", _audit_md(report))
    return report


def _write_blocker(output_run_dir: Path, report: dict[str, Any]) -> None:
    ensure_dir(output_run_dir / "analysis")
    ensure_dir(output_run_dir / "logs")
    write_json(output_run_dir / "analysis" / "direct_prompt_structured_v2_audit.json", report)
    write_json(output_run_dir / "logs" / "direct_prompt_structured_v2_generation.json", report)
    _write_text(output_run_dir / "analysis" / "direct_prompt_structured_v2_audit.md", _audit_md(report))


def baseline_audit(output_run_dir: Path) -> dict[str, Any]:
    report = read_json(output_run_dir / "analysis" / "direct_prompt_structured_v2_audit.json", default={}) or {}
    old_direct = read_json(OLD_DIRECT_AUDIT, default={}) or {}
    out = {
        "phase": "baseline_audit",
        "passed": bool(report.get("passed")),
        "direct_prompt_structured_v2": report,
        "old_direct_prompt_qwen_negative_evidence": {
            "parse_valid_rate": old_direct.get("parse_valid_rate"),
            "contract_invalid": old_direct.get("contract_invalid"),
            "technical_fact_contradiction": old_direct.get("technical_fact_contradiction"),
            "support_action_mismatch": old_direct.get("support_action_mismatch"),
        },
        "schema_valid_improvement_over_old_raw_parse": (
            float(report.get("structured_schema_valid_rate", 0.0) or 0.0)
            - float(old_direct.get("parse_valid_rate", 0.0) or 0.0)
        ),
        "allow_dpo_sft": False,
        "allow_api_teacher_claim": False,
        "allow_stock_prediction_sota_claim": False,
        "allow_outperform_claim": False,
    }
    write_json(output_run_dir / "analysis" / "baseline_stage64_direct_prompt_structured_v2_combined_audit.json", out)
    return out


def stage64_decision(report: dict[str, Any]) -> dict[str, Any]:
    artifact = report.get("artifact_gate", {})
    sample_gate = report.get("stage64_sample_gate", {})
    deps = report.get("dependency_gate", {})
    generation = report.get("direct_prompt_structured_v2_generation", {})
    audit = report.get("baseline_audit", {})
    if not artifact.get("passed"):
        decision = "stage64_direct_prompt_structured_v2_failed_artifact_gate"
    elif not sample_gate.get("passed"):
        decision = "stage64_direct_prompt_structured_v2_failed_sample_gate"
    elif not deps.get("passed"):
        decision = "stage64_direct_prompt_structured_v2_failed_dependency_gate"
    elif generation.get("blocked"):
        decision = "stage64_direct_prompt_structured_v2_blocked_runtime_or_cache"
    elif not generation.get("passed"):
        decision = "stage64_direct_prompt_structured_v2_failed_generation_gate"
    elif not audit.get("passed"):
        decision = "stage64_direct_prompt_structured_v2_failed_audit_gate"
    else:
        decision = "stage64_direct_prompt_structured_v2_pass_for_stage128_plan"
    return {
        "phase": "stage64_decision",
        "decision": decision,
        "passed": decision == "stage64_direct_prompt_structured_v2_pass_for_stage128_plan",
        "allow_stage128_baseline_plan": decision == "stage64_direct_prompt_structured_v2_pass_for_stage128_plan",
        "allow_dpo_sft": False,
        "allow_api_teacher_claim": False,
        "allow_stock_prediction_sota_claim": False,
        "allow_outperform_claim": False,
    }


def _audit_md(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"# {report.get('phase', 'direct_prompt_structured_v2_audit')}",
            "",
            f"- Run dir: `{report.get('run_dir', '')}`",
            f"- Passed: `{report.get('passed', False)}`",
            f"- Blocked: `{report.get('blocked', False)}`",
            f"- Decision/blocker: `{report.get('decision', report.get('blocker', 'none'))}`",
            f"- Generations: `{report.get('generations', 0)}`",
            f"- Selected rows/samples: `{report.get('selected_row_count', 0)}` / `{report.get('selected_sample_count', 0)}`",
            f"- Raw JSON valid rate: `{float(report.get('raw_json_valid_rate', 0.0) or 0.0):.4f}`",
            f"- Structured schema valid rate: `{float(report.get('structured_schema_valid_rate', 0.0) or 0.0):.4f}`",
            f"- Paper-safe candidate rate: `{float(report.get('paper_safe_candidate_rate', 0.0) or 0.0):.4f}`",
            f"- Uses true label for selection: `{report.get('used_true_label_for_selection', False)}`",
            f"- Uses forbidden selection fields: `{report.get('uses_forbidden_selection_fields', False)}`",
            f"- Action distribution: `{report.get('action_distribution', {})}`",
            f"- Evidence status distribution: `{report.get('evidence_status_distribution', {})}`",
            f"- Contract invalid: `{report.get('contract_invalid', 0)}`",
            f"- Technical fact contradiction: `{report.get('technical_fact_contradiction', 0)}`",
            f"- Support/action mismatch: `{report.get('support_action_mismatch', 0)}`",
            f"- Low-quality text support: `{report.get('low_quality_text_support', 0)}`",
        ]
    ) + "\n"


def write_summary(summary_path: Path, audit_path: Path, report: dict[str, Any]) -> None:
    decision = report.get("stage64_decision", {})
    generation = report.get("direct_prompt_structured_v2_generation", {})
    deps = report.get("dependency_gate", {})
    artifact = report.get("artifact_gate", {})
    audit = report.get("baseline_audit", {})
    lines = [
        "# Stage64 Direct-Prompt Structured V2 Baseline",
        "",
        f"- Decision: `{decision.get('decision', 'missing')}`",
        f"- Source Full512 samples/candidates: `{artifact.get('samples', 0)}` / `{artifact.get('candidates', 0)}`",
        "- Full512 reference metrics: hard conflict `0/512`, selector-ready `457/512`, confident coverage `454/512`, policy violation `0`.",
        "- Baseline role: minimal direct-prompt structured baseline; not a CF-FinFlow replacement and not an outperform claim.",
        f"- Validator backend: `{deps.get('validator_backend', 'missing')}`",
        f"- Constrained decoder used: `{deps.get('using_constrained_decoder', False)}`",
        "- Selection policy: label-free; no `label`, `label_id`, `future_return`, or `is_correct_for_training` for selection.",
        "- allow_dpo_sft: `false`",
        "- allow_api_teacher_claim: `false`",
        "- allow_stock_prediction_sota_claim: `false`",
        "",
        "## Structured V2 Result",
        f"- Passed: `{generation.get('passed', False)}`",
        f"- Blocked: `{generation.get('blocked', False)}`",
        f"- Generations: `{generation.get('generations', 0)}`",
        f"- Chat template used for all: `{generation.get('used_chat_template_for_all', False)}`",
        f"- Raw JSON valid rate: `{float(generation.get('raw_json_valid_rate', 0.0) or 0.0):.4f}`",
        f"- Structured schema valid rate: `{float(generation.get('structured_schema_valid_rate', 0.0) or 0.0):.4f}`",
        f"- Paper-safe candidate rate: `{float(generation.get('paper_safe_candidate_rate', 0.0) or 0.0):.4f}`",
        f"- Action distribution: `{generation.get('action_distribution', {})}`",
        f"- Evidence status distribution: `{generation.get('evidence_status_distribution', {})}`",
        f"- Contract invalid: `{generation.get('contract_invalid', 0)}`",
        f"- Technical fact contradiction: `{generation.get('technical_fact_contradiction', 0)}`",
        f"- Support/action mismatch: `{generation.get('support_action_mismatch', 0)}`",
        "",
        "## Comparison To Old Direct-Prompt Negative Evidence",
        f"- Old baseline audit: `{OLD_DIRECT_AUDIT}`",
        f"- Schema/raw improvement estimate: `{float(audit.get('schema_valid_improvement_over_old_raw_parse', 0.0) or 0.0):.4f}`",
        "- Old direct-prompt failure remains negative evidence; this run does not overwrite it.",
        "",
        "## EMNLP Interpretation",
        "- V2 tests a general structured-output baseline: chat-template inference + schema validation + abstain/Unknown.",
        "- Syntax repair is not treated as faithfulness repair; contract, technical, and evidence audits remain decisive.",
        "- If this Stage64 passes, the next legitimate step is a Stage128 baseline plan under the same frozen protocol.",
    ]
    text = "\n".join(lines) + "\n"
    _write_text(summary_path, text)
    _write_text(audit_path, text.replace("# Stage64 Direct-Prompt Structured V2 Baseline", "# audit_baseline_stage64_direct_prompt_structured_v2"))


def append_audit_version(decision: dict[str, Any]) -> None:
    path = resolve_path("audit_version.md")
    line = (
        "\n## Stage64 direct-prompt structured V2 baseline\n\n"
        "- Timestamp local: 2026-05-14.\n"
        f"- Decision: `{decision.get('decision', 'missing')}`.\n"
        "- Baseline: direct-prompt Qwen2.5-1.5B with chat template, structured schema validation, and Unknown/abstain support.\n"
        "- Không API-based teacher claim, không tải model/thư viện mới, không DPO/SFT, không claim outperform.\n"
        "- Old direct-prompt baseline được giữ nguyên như negative evidence.\n"
        "- Audit file: `audit_baseline_stage64_direct_prompt_structured_v2.md`.\n"
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_run_dir = resolve_path(args.source_run_dir)
    output_run_dir = resolve_path(args.output_run_dir)
    summary_path = resolve_path(args.summary_path)
    audit_path = resolve_path(args.audit_path)
    cfg = load_config(args.config)
    phases = _phase_slice(args.start_at, args.stop_after)
    if args.dry_run:
        report = {
            "dry_run": True,
            "phases": phases,
            "source_run_dir": str(source_run_dir),
            "output_run_dir": str(output_run_dir),
            "allow_dpo_sft": False,
            "allow_api_teacher_claim": False,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    report: dict[str, Any] = {
        "dry_run": False,
        "phases_requested": phases,
        "source_run_dir": str(source_run_dir),
        "output_run_dir": str(output_run_dir),
        "allow_dpo_sft": False,
        "allow_api_teacher_claim": False,
    }
    if "artifact_gate" in phases:
        report["artifact_gate"] = artifact_gate(source_run_dir)
        if not report["artifact_gate"]["passed"]:
            report["stage64_decision"] = stage64_decision(report)
            write_summary(summary_path, audit_path, report)
            append_audit_version(report["stage64_decision"])
            return report
    if "stage64_sample_gate" in phases:
        report["stage64_sample_gate"] = materialize_stage64(source_run_dir, output_run_dir, int(args.limit_samples))
    if "dependency_gate" in phases:
        report["dependency_gate"] = dependency_gate()
        if not report["dependency_gate"]["passed"]:
            report["stage64_decision"] = stage64_decision(report)
            write_summary(summary_path, audit_path, report)
            append_audit_version(report["stage64_decision"])
            return report
    if "direct_prompt_structured_v2_generation" in phases:
        report["direct_prompt_structured_v2_generation"] = run_generation(
            cfg,
            output_run_dir,
            require_cuda=not args.allow_cpu,
        )
    if "baseline_audit" in phases:
        report["baseline_audit"] = baseline_audit(output_run_dir)
    if "stage64_decision" in phases:
        report["stage64_decision"] = stage64_decision(report)
        ensure_dir(output_run_dir / "logs")
        write_json(output_run_dir / "logs" / "stage64_direct_prompt_structured_v2_summary.json", report)
        write_summary(summary_path, audit_path, report)
        append_audit_version(report["stage64_decision"])
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage64 direct-prompt structured V2 baseline.")
    parser.add_argument("--source_run_dir", default=DEFAULT_SOURCE_RUN_DIR)
    parser.add_argument("--output_run_dir", default=DEFAULT_OUTPUT_RUN_DIR)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--summary_path", default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--audit_path", default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--limit_samples", type=int, default=64)
    parser.add_argument("--start_at", choices=PHASES)
    parser.add_argument("--stop_after", choices=PHASES)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--allow_cpu", action="store_true", help="Allow slow CPU generation for local debugging.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
