from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from cfflow.data.evidence_filter import (
    build_evidence_auditor_prompt,
    score_text_fact,
    score_text_facts,
)
from cfflow.reward.technical_consistency import (
    contradiction_reasons,
    support_action_mismatch_reasons,
)


TECHNICAL_COMPONENTS = {
    "rsi",
    "macd",
    "adx",
    "trend",
    "sma",
    "ema",
    "volume",
    "obv",
    "technical",
    "technical_card",
}

_CASHTAG_RE = re.compile(r"\$([A-Za-z][A-Za-z0-9.]{0,11})")
_GENERIC_TRAILING_RE = re.compile(r"\b(due to|because|for) the following reasons\s*:?\s*$", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\b(todo|tbd|n/?a|no concise textual facts available)\b", re.IGNORECASE)
_EVIDENCE_DETAIL_RE = re.compile(
    r"\b(rsi|macd|adx|sma|ema|trend|volume|obv|momentum|downtrend|uptrend|director|upgrade|downgrade|earnings|acquire|purchase|short sale|analyst|streaming|report|reports|utilization|trading|polarity_hint|text_fact_\d+)\b",
    re.IGNORECASE,
)
_OPTIONS_SPAM_RE = re.compile(r"\b(call|put|option|options|unusual options|sweep|short sale)\b", re.IGNORECASE)
_RT_RE = re.compile(r"\bRT\s+@", re.IGNORECASE)
_CRYPTO_AMBIGUITY_RE = re.compile(r"\$[A-Za-z]{1,8}official\b|\b(airdrop|token|crypto|defi|web3)\b", re.IGNORECASE)
_ABSENCE_OF_CONTRADICTION_RE = re.compile(
    r"\b(no|not any|without)\s+(clear\s+|direct\s+)?(contradict(?:ing|ory)?|contrary)\s+(information|evidence|signals?)\b",
    re.IGNORECASE,
)
_SUPPORTED_STATUS_RE = re.compile(r"\bmovement is supported\b|\bis supported by\b", re.IGNORECASE)
_UNSUPPORTED_TEXT_SUPPORT_RE = re.compile(
    r"\b(can be inferred|aligns with|supports?|supported by|suggests?|points to|indicates?)\b",
    re.IGNORECASE,
)
_NEGATED_SUPPORT_RE = re.compile(r"\b(does not support|do not support|not support|unsupported|contradicted)\b", re.IGNORECASE)
_SUPPORTED_EVIDENCE_STATUSES = {"supported", "weakly supported", "weakly_supported"}
_EVIDENCE_STATUS_RANK = {
    "supported": 3,
    "weakly supported": 2,
    "weakly_supported": 2,
    "limited": 1,
    "unsupported": 0,
    "contradicted": -1,
    "missing": -1,
    "": -1,
}
_TEXT_REF_RE = re.compile(r"^text[_\s-]*fact[_\s-]*\d+$|^textfact[_\s-]*\d+$", re.IGNORECASE)


def normalize_evidence_used(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return []
        items = re.split(r"[,;]\s*", cleaned)
    else:
        return [str(value)]
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        text = re.sub(r"^text[_\s-]*fact[_\s-]*(\d+)$", r"text_fact_\1", text, flags=re.IGNORECASE)
        text = re.sub(r"^textFact[_\s-]*(\d+)$", r"text_fact_\1", text, flags=re.IGNORECASE)
        if text:
            out.append(text)
    return out


def allowed_evidence_references(sample: dict[str, Any]) -> set[str]:
    facts = (sample.get("text_window") or {}).get("facts") or []
    refs = {f"text_fact_{idx}" for idx, _ in enumerate(facts)}
    refs.update({name.upper() for name in TECHNICAL_COMPONENTS})
    refs.update(TECHNICAL_COMPONENTS)
    return refs


def evidence_grounding_flags(candidate: dict[str, Any], sample: dict[str, Any]) -> list[str]:
    refs = normalize_evidence_used(candidate.get("evidence_used"))
    if not refs:
        return ["missing_evidence_used"]
    allowed = allowed_evidence_references(sample)
    flags: list[str] = []
    for ref in refs:
        normalized = ref.strip()
        if normalized in allowed or normalized.lower() in allowed or normalized.upper() in allowed:
            continue
        flags.append(f"ungrounded_evidence_reference:{normalized}")
    return flags


def generic_or_empty_rationale_flags(candidate: dict[str, Any]) -> list[str]:
    explanation = str(candidate.get("explanation", "")).strip()
    low = explanation.lower()
    words = explanation.split()
    flags: list[str] = []
    if not explanation:
        flags.append("empty_explanation")
        return flags
    if len(words) < 12:
        flags.append("too_short_explanation")
    if _GENERIC_TRAILING_RE.search(explanation):
        flags.append("generic_trailing_reason_stub")
    if _PLACEHOLDER_RE.search(explanation):
        flags.append("placeholder_text")
    explicit_no_usable_text = (
        "no usable directional text facts passed the evidence quality firewall" in low
        or "no usable directional text fact passed the evidence quality firewall" in low
    )
    if "because" in low and not explicit_no_usable_text and not _EVIDENCE_DETAIL_RE.search(explanation):
        flags.append("because_without_specific_evidence")
    return flags


def text_relevance_warnings(sample: dict[str, Any]) -> list[str]:
    ticker = str(sample.get("ticker", "")).upper().strip()
    facts = (sample.get("text_window") or {}).get("facts") or []
    warnings: list[str] = []
    if not facts:
        return ["no_text_facts"]
    target_hits = 0
    multi_ticker = 0
    rt_count = 0
    options_count = 0
    crypto_ambiguity = 0
    for fact in facts:
        text = str(fact)
        cashtags = {tag.upper() for tag in _CASHTAG_RE.findall(text)}
        if ticker and ticker in cashtags:
            target_hits += 1
        if len(cashtags) >= 5:
            multi_ticker += 1
        if _RT_RE.search(text):
            rt_count += 1
        if _OPTIONS_SPAM_RE.search(text):
            options_count += 1
        if _CRYPTO_AMBIGUITY_RE.search(text):
            crypto_ambiguity += 1
    if ticker and target_hits == 0:
        warnings.append("target_ticker_not_found_in_text_facts")
    if multi_ticker > len(facts) / 2:
        warnings.append("multi_ticker_comention_majority")
    elif multi_ticker:
        warnings.append("multi_ticker_comention_present")
    if rt_count > len(facts) / 2:
        warnings.append("retweet_majority")
    elif rt_count:
        warnings.append("retweet_present")
    if options_count:
        warnings.append("options_or_short_sale_alert_present")
    if crypto_ambiguity:
        warnings.append("ticker_or_crypto_ambiguity_warning")
    return warnings


def _fact_quality(sample: dict[str, Any]) -> list[dict[str, Any]]:
    text_window = sample.get("text_window") or {}
    facts = text_window.get("facts") or []
    stored = text_window.get("fact_quality") or []
    if stored and len(stored) == len(facts):
        return [dict(row) for row in stored]
    return score_text_facts(str(sample.get("ticker", "")), facts)


def fact_quality_by_ref(sample: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("fact_id") or f"text_fact_{idx}"): row
        for idx, row in enumerate(_fact_quality(sample))
    }


def sample_evidence_quality_summary(sample: dict[str, Any]) -> dict[str, Any]:
    rows = _fact_quality(sample)
    tier_counts = Counter(str(row.get("evidence_tier", "missing")) for row in rows)
    usable = sum(1 for row in rows if row.get("usable_for_direction"))
    invalid = sum(1 for row in rows if row.get("evidence_tier") == "invalid_for_direction")
    weak = sum(1 for row in rows if row.get("evidence_tier") == "weak_or_ambiguous")
    return {
        "fact_count": len(rows),
        "usable_directional_facts": usable,
        "invalid_directional_facts": invalid,
        "weak_or_ambiguous_facts": weak,
        "tier_counts": dict(tier_counts),
    }


def candidate_text_evidence_quality_flags(candidate: dict[str, Any], sample: dict[str, Any]) -> list[str]:
    refs = normalize_evidence_used(candidate.get("evidence_used"))
    text_refs = [ref for ref in refs if ref.lower().startswith("text_fact_")]
    focus = str(candidate.get("evidence_focus", ""))
    prediction = str(candidate.get("prediction", ""))
    explanation = str(candidate.get("explanation", ""))
    status = str(candidate.get("evidence_status", "")).strip().lower()
    if not status:
        first = re.split(r"(?<=[.!?])\s+", explanation, maxsplit=1)[0].lower()
        for item in ["weakly supported", "supported", "limited", "unsupported", "contradicted"]:
            if item in first:
                status = item
                break
    quality_by_ref = fact_quality_by_ref(sample)
    flags: list[str] = []
    support_like = status in {"supported", "weakly supported"}
    if focus == "text" and not text_refs and support_like:
        flags.append("text_focus_without_text_evidence_reference")
    used_quality: list[dict[str, Any]] = []
    for ref in text_refs:
        quality = quality_by_ref.get(ref)
        if not quality:
            continue
        used_quality.append(quality)
        tier = str(quality.get("evidence_tier", ""))
        if tier == "invalid_for_direction":
            flags.append(f"invalid_directional_text_evidence:{ref}")
        if tier == "weak_or_ambiguous":
            flags.append(f"weak_or_ambiguous_text_evidence:{ref}")
        polarity = str(quality.get("polarity_hint", "unknown"))
        confidence = float(quality.get("polarity_confidence", 0.0) or 0.0)
        if support_like and confidence >= 0.50:
            if prediction == "Positive" and polarity == "negative":
                flags.append(f"text_polarity_mismatch:{ref}:negative_used_for_positive")
            elif prediction == "Negative" and polarity == "positive":
                flags.append(f"text_polarity_mismatch:{ref}:positive_used_for_negative")
    usable = [row for row in used_quality if row.get("usable_for_direction")]
    low = explanation.lower()
    explicit_no_usable_text = (
        "no usable directional text facts passed the evidence quality firewall" in low
        or "no usable directional text fact passed the evidence quality firewall" in low
    )
    if (
        focus == "text"
        and not usable
        and not explicit_no_usable_text
        and _UNSUPPORTED_TEXT_SUPPORT_RE.search(explanation)
        and not _NEGATED_SUPPORT_RE.search(explanation)
    ):
        flags.append("unsupported_text_support_wording")
    if status == "supported" and text_refs and not usable:
        flags.append("supported_without_usable_text_evidence")
    if status == "supported" and any(flag.startswith(("invalid_directional_text_evidence", "weak_or_ambiguous_text_evidence")) for flag in flags):
        flags.append("directional_claim_from_low_quality_text_evidence")
    if _ABSENCE_OF_CONTRADICTION_RE.search(explanation) and (_SUPPORTED_STATUS_RE.search(explanation) or status == "supported"):
        flags.append("absence_of_contradiction_used_as_support")
    return sorted(set(flags))


def candidate_contract_flags(candidate: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any]:
    explanation = str(candidate.get("explanation", ""))
    technical_raw = sample.get("technical_raw") or {}
    support = support_action_mismatch_reasons(
        explanation,
        technical_raw,
        str(candidate.get("prediction", "")),
        str(candidate.get("evidence_focus", "")),
    )
    fact = contradiction_reasons(explanation, technical_raw)
    generic = generic_or_empty_rationale_flags(candidate)
    grounding = evidence_grounding_flags(candidate, sample)
    relevance = text_relevance_warnings(sample)
    text_quality = candidate_text_evidence_quality_flags(candidate, sample)
    technical_overclaim = [
        item
        for item in fact
        if item
        in {
            "overconfident_directional_claim_from_technical_evidence",
            "adx_direction_claim_without_dmi",
            "volume_direction_overclaim",
            "obv_level_direction_claim_without_slope",
            "high_volume_claim_without_high_volume",
            "low_volume_claim_without_low_volume",
        }
    ]
    low_quality_text_support = [
        item
        for item in text_quality
        if item.startswith(
            (
                "invalid_directional_text_evidence",
                "weak_or_ambiguous_text_evidence",
                "supported_without_usable_text_evidence",
                "directional_claim_from_low_quality_text_evidence",
            )
        )
    ]
    unsupported_text_support = [
        item
        for item in text_quality
        if item
        in {
            "unsupported_text_support_wording",
            "absence_of_contradiction_used_as_support",
            "text_focus_without_text_evidence_reference",
        }
    ]
    failure_classes: list[str] = []
    if fact:
        failure_classes.append("technical_fact_contradiction")
    if technical_overclaim:
        failure_classes.append("technical_overclaim")
    if unsupported_text_support:
        failure_classes.append("unsupported_text_support")
    if low_quality_text_support:
        failure_classes.append("low_quality_text_support")
    if support:
        failure_classes.append("support_action_mismatch")
    current_contract_invalid = bool(
        generic
        or grounding
        or unsupported_text_support
        or low_quality_text_support
        or fact
        or support
    )
    return {
        "raw_candidate_contract_invalid": bool(candidate.get("contract_invalid", False)),
        "candidate_contract_invalid": current_contract_invalid,
        "candidate_contract_violations": normalize_evidence_used(candidate.get("contract_violations")),
        "generic_or_empty_rationale_flags": generic,
        "evidence_grounding_flags": grounding,
        "text_relevance_warnings": relevance,
        "text_evidence_quality_flags": text_quality,
        "technical_fact_contradiction_reasons": fact,
        "technical_overclaim_reasons": technical_overclaim,
        "technical_support_action_mismatch_reasons": support,
        "contract_failure_classes": sorted(set(failure_classes)),
        "generic_or_empty_rationale": bool(generic),
        "missing_evidence_used": "missing_evidence_used" in grounding,
        "ungrounded_evidence_reference": any(item.startswith("ungrounded_evidence_reference:") for item in grounding),
        "text_relevance_warning": bool(relevance),
        "directional_text_evidence_issue": any(
            item.startswith(
                (
                    "invalid_directional_text_evidence",
                    "text_polarity_mismatch",
                    "supported_without_usable_text_evidence",
                    "directional_claim_from_low_quality_text_evidence",
                    "absence_of_contradiction_used_as_support",
                    "text_focus_without_text_evidence_reference",
                )
            )
            for item in text_quality
        ),
        "invalid_directional_text_evidence": any(item.startswith("invalid_directional_text_evidence") for item in text_quality),
        "text_polarity_mismatch": any(item.startswith("text_polarity_mismatch") for item in text_quality),
        "supported_without_usable_text_evidence": "supported_without_usable_text_evidence" in text_quality,
        "absence_of_contradiction_as_support": "absence_of_contradiction_used_as_support" in text_quality,
        "technical_fact_contradiction": bool(fact),
        "technical_overclaim": bool(technical_overclaim),
        "unsupported_text_support": bool(unsupported_text_support),
        "low_quality_text_support": bool(low_quality_text_support),
        "technical_support_action_mismatch": bool(support),
    }


def candidate_contract_effective_status(
    candidate: dict[str, Any],
    flags: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the selector-facing contract status for one candidate.

    `raw_candidate_contract_invalid` is kept as diagnostic history. The current
    evaluator decides whether a candidate is eligible now. If the current
    evaluator finds no hard issue but the raw artifact marked the candidate
    invalid, the candidate is repairable/normalizable, not confidently eligible.
    """

    flags = flags or {}
    raw_invalid = bool(flags.get("raw_candidate_contract_invalid", candidate.get("contract_invalid", False)))
    hard_invalid = bool(flags.get("candidate_contract_invalid", False))
    hard_reasons = [str(item) for item in flags.get("contract_failure_classes", []) if str(item)]
    violations = [str(item) for item in flags.get("candidate_contract_violations", []) if str(item)]
    if hard_invalid:
        status = "invalid"
        reason = ";".join(hard_reasons or violations or ["current_contract_violation"])
        selector_eligible = False
        repair_required = False
    elif raw_invalid:
        status = "repairable"
        reason = "raw_invalid_but_current_contract_clean"
        selector_eligible = False
        repair_required = True
    else:
        status = "eligible"
        reason = "current_contract_clean"
        selector_eligible = True
        repair_required = False
    return {
        "raw_contract_invalid": raw_invalid,
        "contract_effective_status": status,
        "selector_eligible": selector_eligible,
        "repair_required": repair_required,
        "contract_effective_reason": reason,
    }


def sample_feasibility_state(
    candidate_rows: list[dict[str, Any]],
    reward_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reward_info = reward_info or {}
    eligible = sum(1 for row in candidate_rows if str(row.get("contract_effective_status")) == "eligible")
    repairable = sum(1 for row in candidate_rows if str(row.get("contract_effective_status")) == "repairable")
    invalid = sum(1 for row in candidate_rows if str(row.get("contract_effective_status")) == "invalid")
    total = len(candidate_rows)
    reward_state = str(reward_info.get("reward_state_v2", ""))
    reward_conflict = bool(reward_info.get("reward_conflict_v2", False)) or reward_state == "reward_conflict"
    reward_uncertain = reward_state == "reward_uncertain"
    if reward_conflict:
        state = "reward_conflict_blocked"
    elif eligible > 0 and reward_uncertain:
        state = "reward_uncertain_diagnostic_only"
    elif eligible > 0:
        state = "selector_ready"
    elif repairable > 0:
        state = "repair_required"
    else:
        state = "abstain_no_faithful_candidate"
    return {
        "eligible_candidate_count": eligible,
        "repairable_candidate_count": repairable,
        "invalid_candidate_count": invalid,
        "all_candidates_invalid": total > 0 and invalid == total,
        "all_candidates_reward_uncertain": total > 0 and reward_uncertain,
        "sample_selector_state": state,
        "selector_confident_allowed": state == "selector_ready",
        "selector_diagnostic_allowed": state in {"selector_ready", "reward_uncertain_diagnostic_only"},
    }


def cf_alignment_conflicts(
    candidates: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    cf_rows: list[dict[str, Any]],
    *,
    min_margin: float = 0.05,
    min_gap: float = 0.01,
) -> dict[str, dict[str, Any]]:
    candidates_by_id = {str(row.get("candidate_id")): row for row in candidates}
    evidence_by_sample = {str(row.get("sample_id")): row for row in evidence_rows}
    cf_by_sample_action: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in cf_rows:
        cand = candidates_by_id.get(str(row.get("candidate_id")))
        if not cand:
            continue
        sample_id = str(row.get("sample_id") or cand.get("sample_id"))
        action = str(cand.get("prediction", ""))
        try:
            value = float(row.get("cf_sensitivity_margin_weighted", row.get("cf_sensitivity", 0.0)) or 0.0)
        except Exception:
            value = 0.0
        cf_by_sample_action[sample_id][action].append(value)

    out: dict[str, dict[str, Any]] = {}
    for sample_id, by_action in cf_by_sample_action.items():
        evidence = evidence_by_sample.get(sample_id, {})
        pred = str(evidence.get("evidence_pred", "Unknown"))
        try:
            margin = float(evidence.get("evidence_margin", 0.0) or 0.0)
        except Exception:
            margin = 0.0
        if pred not in {"Positive", "Negative"} or margin <= min_margin:
            out[sample_id] = {
                "cf_alignment_conflict": False,
                "reason": "evidence_action_unknown_or_low_margin",
                "evidence_pred": pred,
                "evidence_margin": margin,
                "aligned_cf_mean": 0.0,
                "opposite_cf_mean": 0.0,
                "cf_gap_opposite_minus_aligned": 0.0,
            }
            continue
        opposite = "Negative" if pred == "Positive" else "Positive"
        aligned_values = by_action.get(pred, [])
        opposite_values = by_action.get(opposite, [])
        aligned = sum(aligned_values) / len(aligned_values) if aligned_values else 0.0
        opposite_mean = sum(opposite_values) / len(opposite_values) if opposite_values else 0.0
        gap = opposite_mean - aligned
        conflict = gap > min_gap
        out[sample_id] = {
            "cf_alignment_conflict": conflict,
            "reason": "opposite_action_weighted_cf_higher" if conflict else "aligned_or_tied",
            "evidence_pred": pred,
            "evidence_margin": margin,
            "aligned_cf_mean": aligned,
            "opposite_cf_mean": opposite_mean,
            "cf_gap_opposite_minus_aligned": gap,
        }
    return out


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _mean_float(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _normalized_status(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", " ").replace("_", " ")


def _evidence_status_rank(value: Any) -> int:
    return _EVIDENCE_STATUS_RANK.get(_normalized_status(value), -1)


def candidate_evidence_channel(candidate: dict[str, Any]) -> str:
    """Return the coarse evidence channel used by a candidate explanation.

    This is deliberately label-free. It relies only on the candidate's declared
    evidence focus and grounded evidence references, not on the true label.
    """

    focus = str(candidate.get("evidence_focus") or candidate.get("candidate_variant") or "").lower()
    refs = normalize_evidence_used(candidate.get("evidence_used"))
    has_text = "text" in focus or any(_TEXT_REF_RE.match(ref.strip()) for ref in refs)
    has_technical = "technical" in focus or any(str(ref).strip().lower() in TECHNICAL_COMPONENTS for ref in refs)
    if has_text and has_technical:
        return "mixed"
    if has_text:
        return "text"
    if has_technical:
        return "technical"
    return "unknown"


def reward_readiness_v2(
    candidates: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    cf_rows: list[dict[str, Any]],
    *,
    confident_margin: float = 0.20,
    min_abs_gap: float = 0.02,
    min_rel_gap: float = 0.50,
    min_conflicting_cf_types: int = 2,
) -> dict[str, dict[str, Any]]:
    """Classify reward readiness without conflating candidate-drop and evidence-shift.

    V1 used the maximum of evidence-action shift and candidate-action support drop as
    one CF sensitivity score, then compared action-level means. V2 keeps those axes
    separate and treats low-margin evidence predictions as uncertainty, not conflict.
    """

    candidates_by_id = {str(row.get("candidate_id")): row for row in candidates}
    evidence_by_sample = {str(row.get("sample_id")): row for row in evidence_rows}
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "eligible_evidence_shift_by_action": defaultdict(list),
            "eligible_candidate_drop_by_action": defaultdict(list),
            "eligible_cf_type_evidence_shift_by_action": defaultdict(lambda: defaultdict(list)),
            "eligible_candidate_ids_by_action": defaultdict(set),
            "all_evidence_shift_by_action": defaultdict(list),
            "all_candidate_drop_by_action": defaultdict(list),
            "cf_types": set(),
        }
    )
    for row in cf_rows:
        cand = candidates_by_id.get(str(row.get("candidate_id")))
        if not cand:
            continue
        sample_id = str(row.get("sample_id") or cand.get("sample_id"))
        action = str(cand.get("prediction", ""))
        if action not in {"Positive", "Negative"}:
            continue
        cf_type = str(row.get("cf_type") or "unknown")
        evidence_shift = _safe_float(
            row.get("evidence_action_shift_margin_weighted", row.get("cf_sensitivity_margin_weighted", 0.0))
        )
        candidate_drop = _safe_float(
            row.get("candidate_action_support_drop_margin_weighted", row.get("cf_sensitivity_margin_weighted", 0.0))
        )
        sample_group = grouped[sample_id]
        sample_group["cf_types"].add(cf_type)
        sample_group["all_evidence_shift_by_action"][action].append(evidence_shift)
        sample_group["all_candidate_drop_by_action"][action].append(candidate_drop)
        status = _normalized_status(cand.get("evidence_status", ""))
        if status not in _SUPPORTED_EVIDENCE_STATUSES:
            continue
        sample_group["eligible_evidence_shift_by_action"][action].append(evidence_shift)
        sample_group["eligible_candidate_drop_by_action"][action].append(candidate_drop)
        sample_group["eligible_cf_type_evidence_shift_by_action"][cf_type][action].append(evidence_shift)
        sample_group["eligible_candidate_ids_by_action"][action].add(str(cand.get("candidate_id")))

    out: dict[str, dict[str, Any]] = {}
    all_sample_ids = set(grouped) | set(evidence_by_sample)
    for sample_id in sorted(all_sample_ids):
        evidence = evidence_by_sample.get(sample_id, {})
        pred = str(evidence.get("evidence_pred", "Unknown"))
        margin = _safe_float(evidence.get("evidence_margin", 0.0))
        sample_group = grouped.get(sample_id, {})
        if pred not in {"Positive", "Negative"} or margin < confident_margin:
            out[sample_id] = {
                "reward_state_v2": "reward_uncertain",
                "reward_conflict_v2": False,
                "reward_readiness_reason_v2": "evidence_action_unknown_or_low_margin",
                "evidence_pred": pred,
                "evidence_margin": margin,
                "aligned_evidence_shift_mean_v2": 0.0,
                "opposite_evidence_shift_mean_v2": 0.0,
                "cf_gap_opposite_minus_aligned_v2": 0.0,
                "cf_relative_gap_v2": 0.0,
                "conflicting_cf_type_count_v2": 0,
                "aligned_candidate_drop_mean_v2": 0.0,
                "opposite_candidate_drop_mean_v2": 0.0,
                "aligned_eligible_candidates_v2": 0,
                "opposite_eligible_candidates_v2": 0,
            }
            continue
        opposite = "Negative" if pred == "Positive" else "Positive"
        eligible_evidence = sample_group.get("eligible_evidence_shift_by_action", {})
        eligible_drops = sample_group.get("eligible_candidate_drop_by_action", {})
        eligible_ids = sample_group.get("eligible_candidate_ids_by_action", {})
        aligned_values = list(eligible_evidence.get(pred, []))
        opposite_values = list(eligible_evidence.get(opposite, []))
        aligned_drop = _mean_float(list(eligible_drops.get(pred, [])))
        opposite_drop = _mean_float(list(eligible_drops.get(opposite, [])))
        aligned = _mean_float(aligned_values)
        opposite_mean = _mean_float(opposite_values)
        gap = opposite_mean - aligned
        rel_gap = gap / max(abs(aligned), min_abs_gap, 1e-12)
        cf_type_gaps: dict[str, float] = {}
        conflicting_cf_types = 0
        for cf_type, by_action in sample_group.get("eligible_cf_type_evidence_shift_by_action", {}).items():
            aligned_cf = _mean_float(list(by_action.get(pred, [])))
            opposite_cf = _mean_float(list(by_action.get(opposite, [])))
            type_gap = opposite_cf - aligned_cf
            cf_type_gaps[str(cf_type)] = type_gap
            if type_gap > min_abs_gap and (type_gap / max(abs(aligned_cf), min_abs_gap, 1e-12)) > min_rel_gap:
                conflicting_cf_types += 1
        aligned_n = len(eligible_ids.get(pred, set()))
        opposite_n = len(eligible_ids.get(opposite, set()))
        if opposite_n == 0:
            state = "reward_consistent"
            reason = "no_supported_opposite_action_candidate"
            conflict = False
        elif not aligned_values and opposite_values:
            conflict = gap > min_abs_gap and rel_gap > min_rel_gap and conflicting_cf_types >= min_conflicting_cf_types
            state = "reward_conflict" if conflict else "reward_uncertain"
            reason = "opposite_supported_no_aligned_supported_candidate" if conflict else "insufficient_stable_cf_gap"
        else:
            conflict = gap > min_abs_gap and rel_gap > min_rel_gap and conflicting_cf_types >= min_conflicting_cf_types
            state = "reward_conflict" if conflict else "reward_consistent"
            reason = "opposite_supported_cf_shift_higher" if conflict else "aligned_or_unstable_cf_gap"
        out[sample_id] = {
            "reward_state_v2": state,
            "reward_conflict_v2": conflict,
            "reward_readiness_reason_v2": reason,
            "evidence_pred": pred,
            "evidence_margin": margin,
            "aligned_evidence_shift_mean_v2": aligned,
            "opposite_evidence_shift_mean_v2": opposite_mean,
            "cf_gap_opposite_minus_aligned_v2": gap,
            "cf_relative_gap_v2": rel_gap,
            "conflicting_cf_type_count_v2": conflicting_cf_types,
            "cf_type_gaps_v2": dict(sorted(cf_type_gaps.items())),
            "aligned_candidate_drop_mean_v2": aligned_drop,
            "opposite_candidate_drop_mean_v2": opposite_drop,
            "aligned_eligible_candidates_v2": aligned_n,
            "opposite_eligible_candidates_v2": opposite_n,
            "all_cf_types_v2": sorted(str(item) for item in sample_group.get("cf_types", set())),
        }
    return out


def reward_readiness_v4(
    candidates: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    cf_rows: list[dict[str, Any]],
    *,
    confident_margin: float = 0.20,
    min_abs_gap: float = 0.02,
    min_rel_gap: float = 0.50,
    min_conflicting_cf_types: int = 2,
) -> dict[str, dict[str, Any]]:
    """Classify reward readiness with channel-aware selective abstention.

    V4 keeps the label-free V2/V3 contract but avoids treating all opposite
    supported CF gaps as hard conflicts. It distinguishes:
    - cross-channel disagreement: uncertainty, not hard conflict;
    - weak-status symmetry: uncertainty, not hard conflict;
    - same-channel or no-aligned-supported dominance: hard conflict when the CF
      gap is stable across the configured perturbation criteria.
    """

    candidates_by_id = {str(row.get("candidate_id")): row for row in candidates}
    candidates_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        candidates_by_sample[str(row.get("sample_id", ""))].append(row)
    evidence_by_sample = {str(row.get("sample_id")): row for row in evidence_rows}
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "eligible_evidence_shift_by_action": defaultdict(list),
            "eligible_candidate_drop_by_action": defaultdict(list),
            "eligible_cf_type_evidence_shift_by_action": defaultdict(lambda: defaultdict(list)),
            "eligible_candidate_ids_by_action": defaultdict(set),
            "all_evidence_shift_by_action": defaultdict(list),
            "all_candidate_drop_by_action": defaultdict(list),
            "cf_types": set(),
        }
    )
    for row in cf_rows:
        cand = candidates_by_id.get(str(row.get("candidate_id")))
        if not cand:
            continue
        sample_id = str(row.get("sample_id") or cand.get("sample_id"))
        action = str(cand.get("prediction", ""))
        if action not in {"Positive", "Negative"}:
            continue
        cf_type = str(row.get("cf_type") or "unknown")
        evidence_shift = _safe_float(
            row.get("evidence_action_shift_margin_weighted", row.get("cf_sensitivity_margin_weighted", 0.0))
        )
        candidate_drop = _safe_float(
            row.get("candidate_action_support_drop_margin_weighted", row.get("cf_sensitivity_margin_weighted", 0.0))
        )
        sample_group = grouped[sample_id]
        sample_group["cf_types"].add(cf_type)
        sample_group["all_evidence_shift_by_action"][action].append(evidence_shift)
        sample_group["all_candidate_drop_by_action"][action].append(candidate_drop)
        status = _normalized_status(cand.get("evidence_status", ""))
        if status not in _SUPPORTED_EVIDENCE_STATUSES:
            continue
        sample_group["eligible_evidence_shift_by_action"][action].append(evidence_shift)
        sample_group["eligible_candidate_drop_by_action"][action].append(candidate_drop)
        sample_group["eligible_cf_type_evidence_shift_by_action"][cf_type][action].append(evidence_shift)
        sample_group["eligible_candidate_ids_by_action"][action].add(str(cand.get("candidate_id")))

    out: dict[str, dict[str, Any]] = {}
    all_sample_ids = set(grouped) | set(evidence_by_sample) | set(candidates_by_sample)
    for sample_id in sorted(all_sample_ids):
        evidence = evidence_by_sample.get(sample_id, {})
        pred = str(evidence.get("evidence_pred", "Unknown"))
        margin = _safe_float(evidence.get("evidence_margin", 0.0))
        sample_group = grouped.get(sample_id, {})
        base = {
            "evidence_pred": pred,
            "evidence_margin": margin,
            "aligned_evidence_shift_mean_v4": 0.0,
            "opposite_evidence_shift_mean_v4": 0.0,
            "cf_gap_opposite_minus_aligned_v4": 0.0,
            "cf_relative_gap_v4": 0.0,
            "conflicting_cf_type_count_v4": 0,
            "cf_type_gaps_v4": {},
            "aligned_candidate_drop_mean_v4": 0.0,
            "opposite_candidate_drop_mean_v4": 0.0,
            "aligned_eligible_candidates_v4": 0,
            "opposite_eligible_candidates_v4": 0,
            "aligned_supported_candidates_v4": 0,
            "opposite_supported_candidates_v4": 0,
            "aligned_evidence_channels_v4": [],
            "opposite_evidence_channels_v4": [],
            "all_cf_types_v4": sorted(str(item) for item in sample_group.get("cf_types", set())),
        }
        if pred not in {"Positive", "Negative"} or margin < confident_margin:
            out[sample_id] = {
                **base,
                "reward_state_v4": "reward_uncertain_low_margin",
                "reward_state_v2": "reward_uncertain",
                "reward_conflict_v4": False,
                "reward_conflict_v2": False,
                "reward_readiness_reason_v4": "evidence_action_unknown_or_low_margin",
                "reward_readiness_reason_v2": "evidence_action_unknown_or_low_margin",
            }
            continue

        opposite = "Negative" if pred == "Positive" else "Positive"
        eligible_evidence = sample_group.get("eligible_evidence_shift_by_action", {})
        eligible_drops = sample_group.get("eligible_candidate_drop_by_action", {})
        eligible_ids = sample_group.get("eligible_candidate_ids_by_action", {})
        aligned_values = list(eligible_evidence.get(pred, []))
        opposite_values = list(eligible_evidence.get(opposite, []))
        aligned = _mean_float(aligned_values)
        opposite_mean = _mean_float(opposite_values)
        gap = opposite_mean - aligned
        rel_gap = gap / max(abs(aligned), min_abs_gap, 1e-12)
        cf_type_gaps: dict[str, float] = {}
        conflicting_cf_types = 0
        for cf_type, by_action in sample_group.get("eligible_cf_type_evidence_shift_by_action", {}).items():
            aligned_cf = _mean_float(list(by_action.get(pred, [])))
            opposite_cf = _mean_float(list(by_action.get(opposite, [])))
            type_gap = opposite_cf - aligned_cf
            cf_type_gaps[str(cf_type)] = type_gap
            if type_gap > min_abs_gap and (type_gap / max(abs(aligned_cf), min_abs_gap, 1e-12)) > min_rel_gap:
                conflicting_cf_types += 1
        stable_gap = gap > min_abs_gap and rel_gap > min_rel_gap and conflicting_cf_types >= min_conflicting_cf_types

        sample_candidates = candidates_by_sample.get(sample_id, [])
        aligned_supported = [
            row
            for row in sample_candidates
            if str(row.get("prediction")) == pred and _normalized_status(row.get("evidence_status")) in _SUPPORTED_EVIDENCE_STATUSES
        ]
        opposite_supported = [
            row
            for row in sample_candidates
            if str(row.get("prediction")) == opposite and _normalized_status(row.get("evidence_status")) in _SUPPORTED_EVIDENCE_STATUSES
        ]
        aligned_strong = [row for row in aligned_supported if _evidence_status_rank(row.get("evidence_status")) >= 3]
        opposite_strong = [row for row in opposite_supported if _evidence_status_rank(row.get("evidence_status")) >= 3]
        aligned_channels = {candidate_evidence_channel(row) for row in aligned_strong}
        opposite_channels = {candidate_evidence_channel(row) for row in opposite_strong}
        aligned_any_channels = {candidate_evidence_channel(row) for row in aligned_supported}
        opposite_any_channels = {candidate_evidence_channel(row) for row in opposite_supported}
        same_strong_channels = (aligned_channels & opposite_channels) - {"unknown"}
        mixed_opposite_channels = {channel for channel in opposite_channels if channel in {"text", "technical", "mixed"}}
        aligned_drop = _mean_float(list(eligible_drops.get(pred, [])))
        opposite_drop = _mean_float(list(eligible_drops.get(opposite, [])))
        aligned_n = len(eligible_ids.get(pred, set()))
        opposite_n = len(eligible_ids.get(opposite, set()))
        base.update(
            {
                "aligned_evidence_shift_mean_v4": aligned,
                "opposite_evidence_shift_mean_v4": opposite_mean,
                "cf_gap_opposite_minus_aligned_v4": gap,
                "cf_relative_gap_v4": rel_gap,
                "conflicting_cf_type_count_v4": conflicting_cf_types,
                "cf_type_gaps_v4": dict(sorted(cf_type_gaps.items())),
                "aligned_candidate_drop_mean_v4": aligned_drop,
                "opposite_candidate_drop_mean_v4": opposite_drop,
                "aligned_eligible_candidates_v4": aligned_n,
                "opposite_eligible_candidates_v4": opposite_n,
                "aligned_supported_candidates_v4": len(aligned_supported),
                "opposite_supported_candidates_v4": len(opposite_supported),
                "aligned_evidence_channels_v4": sorted(aligned_any_channels),
                "opposite_evidence_channels_v4": sorted(opposite_any_channels),
            }
        )

        if not opposite_supported:
            state = "reward_consistent"
            reason = "no_supported_opposite_action_candidate"
        elif not stable_gap:
            if opposite_strong and not aligned_supported:
                state = "reward_uncertain_no_aligned_supported_candidate"
                reason = "opposite_supported_no_aligned_supported_candidate_but_unstable_cf_gap"
            elif opposite_strong and not aligned_strong:
                state = "reward_uncertain_weak_aligned_vs_strong_opposite"
                reason = "strong_opposite_but_only_weak_aligned_candidate_and_unstable_cf_gap"
            else:
                state = "reward_consistent"
                reason = "aligned_or_unstable_cf_gap"
        elif opposite_strong and not aligned_strong:
            state = "reward_conflict_no_aligned_supported_candidate"
            reason = "opposite_supported_no_aligned_supported_candidate"
        elif same_strong_channels:
            state = "reward_conflict_same_channel"
            reason = "opposite_supported_cf_shift_higher_same_channel"
        elif len(mixed_opposite_channels) >= 2 and len(opposite_strong) > len(aligned_strong):
            state = "reward_conflict_multi_channel_opposite_dominates"
            reason = "multi_channel_opposite_supported_cf_shift_higher"
        elif aligned_strong and opposite_strong:
            state = "reward_uncertain_channel_disagreement"
            reason = "cross_channel_disagreement_text_vs_technical"
        elif not aligned_strong and not opposite_strong:
            state = "reward_uncertain_weak_status_symmetry"
            reason = "weak_status_symmetry"
        else:
            state = "reward_consistent"
            reason = "aligned_or_non_hard_opposite_gap"

        conflict = state.startswith("reward_conflict")
        coarse = "reward_conflict" if conflict else ("reward_consistent" if state == "reward_consistent" else "reward_uncertain")
        out[sample_id] = {
            **base,
            "reward_state_v4": state,
            "reward_state_v2": coarse,
            "reward_conflict_v4": conflict,
            "reward_conflict_v2": conflict,
            "reward_readiness_reason_v4": reason,
            "reward_readiness_reason_v2": reason,
        }
    return out


def readiness_decision(summary: dict[str, Any]) -> str:
    total = int(summary.get("candidates", 0) or 0)
    contract_invalid = int(summary.get("contract_invalid_rows", 0) or 0)
    generic = int(summary.get("generic_or_empty_rationale_rows", 0) or 0)
    missing = int(summary.get("missing_evidence_used_rows", 0) or 0)
    ungrounded = int(summary.get("ungrounded_evidence_reference_rows", 0) or 0)
    support = int(summary.get("support_action_mismatch_rows", 0) or 0)
    cf_conflict = int(
        summary.get(
            "reward_conflict_samples_v2",
            summary.get("cf_alignment_conflict_samples", 0),
        )
        or 0
    )
    text_quality = int(summary.get("directional_text_evidence_issue_rows", 0) or 0)
    technical_fact = int(summary.get("technical_fact_contradiction_rows", 0) or 0)
    unsupported_text = int(summary.get("unsupported_text_support_rows", 0) or 0)
    low_quality_text = int(summary.get("low_quality_text_support_rows", 0) or 0)
    all_invalid_samples = int(summary.get("all_candidates_invalid_sample_count", 0) or 0)
    repair_required_samples = int(summary.get("repair_required_samples", 0) or 0)
    abstain_no_faithful = int(summary.get("abstain_no_faithful_candidate_samples", 0) or 0)
    selector_ready_samples = int(summary.get("selector_ready_samples", 0) or 0)
    reward_uncertain_diag = int(summary.get("reward_uncertain_diagnostic_only_samples", 0) or 0)
    gate = summary.get("acceptance_gate", {}) if isinstance(summary.get("acceptance_gate"), dict) else {}
    default_contract_invalid_max = max(2, int(round(total * 0.03125))) if total else 2
    contract_invalid_max = int(gate.get("contract_invalid_max", default_contract_invalid_max) or default_contract_invalid_max)
    default_technical_max = max(2, int(round(total * 0.03125))) if total else 2
    technical_max = int(gate.get("technical_fact_contradiction_max", default_technical_max) or default_technical_max)
    samples = int(summary.get("samples", 0) or 0)
    default_selector_ready_min = max(1, samples - 3) if samples else 0
    selector_ready_min = int(gate.get("selector_ready_min", default_selector_ready_min) or default_selector_ready_min)
    default_abstain_diag_max = min(3, samples) if samples else 0
    abstain_diag_max = int(gate.get("abstain_or_diagnostic_only_max", default_abstain_diag_max) or default_abstain_diag_max)
    if cf_conflict > 0:
        return "needs_reward_judge_repair"
    if all_invalid_samples > 0 or repair_required_samples > 0 or abstain_no_faithful > 0:
        return "needs_candidate_prompt_repair"
    if selector_ready_min and selector_ready_samples < selector_ready_min:
        return "needs_candidate_prompt_repair"
    if reward_uncertain_diag > abstain_diag_max:
        return "needs_reward_judge_repair"
    if contract_invalid > contract_invalid_max or generic > 2 or missing > 0 or ungrounded > 0 or support > 1 or unsupported_text > 0:
        return "needs_candidate_prompt_repair"
    if technical_fact > technical_max:
        return "needs_technical_language_repair"
    if text_quality > 0 or low_quality_text > 0:
        return "needs_evidence_filtering"
    return "pre_selector_ready"


def summarize_flags(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counters: dict[str, Counter[str]] = {
        "generic_or_empty_rationale_flags": Counter(),
        "evidence_grounding_flags": Counter(),
        "text_relevance_warnings": Counter(),
        "text_evidence_quality_flags": Counter(),
        "technical_fact_contradiction_reasons": Counter(),
        "technical_overclaim_reasons": Counter(),
        "technical_support_action_mismatch_reasons": Counter(),
        "contract_failure_classes": Counter(),
        "candidate_contract_violations": Counter(),
    }
    for row in rows:
        for key, counter in counters.items():
            value = row.get(key, "")
            if key == "candidate_contract_violations" and not value:
                value = row.get("contract_violations", "")
            for item in str(value).split(";"):
                if item:
                    counter[item] += 1
    return {key: dict(counter) for key, counter in counters.items()}
