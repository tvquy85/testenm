#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from cfflow.utils.io import ensure_dir, read_jsonl, write_csv_dicts, write_json, write_jsonl


READY = "v41c_ready_for_stage64_plan"
NEEDS_OBJECTIVE = "v41c_needs_selector_objective_fix"
FAILED = "v41c_failed_contract_or_reward"

STATUS_RANK = {
    "supported": 3,
    "weakly_supported": 2,
    "weakly supported": 2,
    "limited": 1,
    "unsupported": 0,
    "contradicted": -1,
    "missing": -1,
    "": -1,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def normalize_status(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", " ")
    if text in {"weakly supported", "weakly_supported"}:
        return "weakly_supported"
    if text in STATUS_RANK:
        return text
    return "missing"


def status_rank(value: Any) -> int:
    return STATUS_RANK.get(normalize_status(value), -1)


def _find_scores(selector_run_dir: Path) -> Path:
    candidates = [
        selector_run_dir / "data" / "rewards" / "candidate_scores_selector_v41.jsonl",
        selector_run_dir / "data" / "rewards" / "candidate_scores.jsonl",
        selector_run_dir / "candidate_scores_selector_v41.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path
    found = sorted(selector_run_dir.rglob("*candidate*score*.jsonl"))
    if found:
        return found[0]
    raise FileNotFoundError(f"Không tìm thấy candidate score JSONL trong {selector_run_dir}")


def _hard_invalid(candidate: dict[str, Any], feature: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    checks = {
        "contract_invalid": candidate.get("contract_invalid"),
        "contract_effective_invalid": feature.get("f_contract_effective_invalid"),
        "repair_required": feature.get("f_contract_repair_required"),
        "selector_ineligible": 1.0 - _float(feature.get("f_selector_eligible"), 1.0),
        "technical_fact_contradiction": feature.get("f_contract_technical_fact_contradiction"),
        "support_action_mismatch": feature.get("f_contract_support_action_mismatch"),
        "technical_support_mismatch": feature.get("f_technical_support_mismatch_count"),
        "low_quality_text_support": feature.get("f_low_quality_text_support"),
        "unsupported_text_support": feature.get("f_unsupported_text_support"),
    }
    for name, value in checks.items():
        if name == "selector_ineligible":
            if _float(value) > 0:
                reasons.append(name)
        elif _truthy(value) or _float(value) > 0:
            reasons.append(name)
    return bool(reasons), reasons


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, ""))].append(row)
    return grouped


def _score_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("candidate_id")): row for row in rows if row.get("candidate_id") is not None}


def _candidate_tiebreak_score(score: dict[str, Any]) -> float:
    for name in ("selector_score", "score", "r_total", "p_orig", "f_evidence_action_prob"):
        if name in score:
            return _float(score.get(name))
    return 0.0


def _candidate_policy_tuple(candidate: dict[str, Any], feature: dict[str, Any], score: dict[str, Any]) -> tuple:
    hard_invalid, _ = _hard_invalid(candidate, feature)
    eligible = (not hard_invalid) and _float(feature.get("f_selector_eligible"), 1.0) > 0
    return (
        1 if eligible else 0,
        status_rank(candidate.get("evidence_status")) if eligible else -99,
        _candidate_tiebreak_score(score),
        str(candidate.get("candidate_id", "")),
    )


def rank_sample(
    sample_id: str,
    candidates: list[dict[str, Any]],
    features: dict[str, dict[str, Any]],
    original_scores: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ranked = []
    eligible_status_ranks = []
    for candidate in candidates:
        cid = str(candidate.get("candidate_id"))
        feature = features.get(cid, {})
        score = original_scores.get(cid, {})
        hard_invalid, hard_reasons = _hard_invalid(candidate, feature)
        eligible = (not hard_invalid) and _float(feature.get("f_selector_eligible"), 1.0) > 0
        status = normalize_status(candidate.get("evidence_status"))
        if eligible:
            eligible_status_ranks.append(status_rank(status))
        ranked.append(
            {
                "candidate": candidate,
                "feature": feature,
                "score": score,
                "hard_invalid": hard_invalid,
                "hard_invalid_reasons": hard_reasons,
                "selector_eligible_for_v41c": eligible,
                "evidence_status": status,
                "evidence_status_rank": status_rank(status),
                "v41_original_score": _candidate_tiebreak_score(score),
                "policy_tuple": _candidate_policy_tuple(candidate, feature, score),
            }
        )
    ranked.sort(key=lambda row: row["policy_tuple"], reverse=True)
    best_eligible_rank = max(eligible_status_ranks, default=-1)
    sample_state = str(
        ranked[0]["feature"].get("sample_selector_state")
        or ranked[0]["candidate"].get("sample_selector_state")
        or "unknown"
    ) if ranked else "missing"
    diagnostic_only = sample_state != "selector_ready" or any(
        _float(row["feature"].get("f_sample_reward_uncertain_diagnostic_only"), 0.0) > 0 for row in ranked
    )
    summary = {
        "sample_id": sample_id,
        "sample_selector_state": sample_state,
        "sample_reward_uncertain_diagnostic_only": diagnostic_only,
        "eligible_candidate_count": sum(1 for row in ranked if row["selector_eligible_for_v41c"]),
        "best_eligible_evidence_status_rank": best_eligible_rank,
        "best_eligible_evidence_statuses": ";".join(
            sorted(
                {row["evidence_status"] for row in ranked if row["selector_eligible_for_v41c"]},
                key=status_rank,
                reverse=True,
            )
        ),
    }
    return ranked, summary


def _selected_confidence_class(selected: dict[str, Any], sample_summary: dict[str, Any]) -> tuple[str, str]:
    if sample_summary["sample_reward_uncertain_diagnostic_only"] or sample_summary["sample_selector_state"] != "selector_ready":
        return "diagnostic_only", f"sample_state={sample_summary['sample_selector_state']}"
    if selected["hard_invalid"] or not selected["selector_eligible_for_v41c"]:
        return "policy_violation", "selected_candidate_hard_invalid"
    if selected["evidence_status_rank"] < 2:
        return "low_confidence", "best_available_candidate_has_limited_or_unsupported_evidence"
    return "confident", "selected_top_evidence_tier_candidate"


def materialize_constrained_scores(
    source_run_dir: Path,
    selector_run_dir: Path,
    output_run_dir: Path,
    min_confident_coverage: float,
) -> dict[str, Any]:
    candidates = read_jsonl(source_run_dir / "data" / "candidates" / "candidates.jsonl")
    features = {
        str(row.get("candidate_id")): row
        for row in read_jsonl(source_run_dir / "data" / "rewards" / "selector_features_v4.jsonl")
        if row.get("candidate_id") is not None
    }
    score_path = _find_scores(selector_run_dir)
    original_scores = _score_map(read_jsonl(score_path))
    by_sample = _group(candidates, "sample_id")

    score_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for sample_id in sorted(by_sample):
        ranked, sample_summary = rank_sample(sample_id, by_sample[sample_id], features, original_scores)
        selected = ranked[0] if ranked else {}
        selected_class, selected_reason = _selected_confidence_class(selected, sample_summary) if selected else ("missing", "no_candidates")
        for idx, item in enumerate(ranked, start=1):
            candidate = item["candidate"]
            cid = str(candidate.get("candidate_id"))
            base = dict(original_scores.get(cid, {}))
            base.update(
                {
                    "candidate_id": cid,
                    "sample_id": sample_id,
                    "split": base.get("split") or candidate.get("split"),
                    "selector_model": "constrained_selector_v41c",
                    "selector_family": "constrained_evidence_status_ranker",
                    "selector_v41_view": "selector_v41c",
                    "paper_safe": not sample_summary["sample_reward_uncertain_diagnostic_only"],
                    "diagnostic_only": sample_summary["sample_reward_uncertain_diagnostic_only"],
                    "uses_label_for_selection": False,
                    "uses_test_for_model_selection": False,
                    "target_action": candidate.get("prediction"),
                    "prediction": candidate.get("prediction"),
                    "prompt_variant": candidate.get("prompt_variant"),
                    "evidence_status": item["evidence_status"],
                    "evidence_status_rank": item["evidence_status_rank"],
                    "selector_eligible_for_v41c": item["selector_eligible_for_v41c"],
                    "hard_invalid_for_v41c": item["hard_invalid"],
                    "hard_invalid_reasons_v41c": ";".join(item["hard_invalid_reasons"]),
                    "v41_original_score": item["v41_original_score"],
                    "selector_score": item["evidence_status_rank"] * 1_000_000
                    + (1 if item["selector_eligible_for_v41c"] else -1_000_000)
                    + item["v41_original_score"],
                    "r_total": item["evidence_status_rank"] * 1_000_000
                    + (1 if item["selector_eligible_for_v41c"] else -1_000_000)
                    + item["v41_original_score"],
                    "rank": idx,
                    "selected_by_constrained_selector": idx == 1,
                    "sample_selector_state": sample_summary["sample_selector_state"],
                    "sample_reward_uncertain_diagnostic_only": sample_summary["sample_reward_uncertain_diagnostic_only"],
                    "selector_confidence_class": selected_class if idx == 1 else "",
                    "selector_confidence_reason": selected_reason if idx == 1 else "",
                }
            )
            score_rows.append(base)
        sample_rows.append(
            {
                **sample_summary,
                "selected_candidate_id": selected["candidate"].get("candidate_id") if selected else "",
                "selected_prediction": selected["candidate"].get("prediction") if selected else "",
                "selected_prompt_variant": selected["candidate"].get("prompt_variant") if selected else "",
                "selected_evidence_status": selected.get("evidence_status", "") if selected else "",
                "selected_evidence_status_rank": selected.get("evidence_status_rank", "") if selected else "",
                "selected_v41_original_score": selected.get("v41_original_score", "") if selected else "",
                "selector_confidence_class": selected_class,
                "selector_confidence_reason": selected_reason,
            }
        )

    class_counts = Counter(str(row["selector_confidence_class"]) for row in sample_rows)
    confident = [row for row in sample_rows if row["selector_confidence_class"] == "confident"]
    confident_positive = sum(1 for row in confident if row.get("selected_prediction") == "Positive")
    summary = {
        "samples": len(sample_rows),
        "candidates": len(score_rows),
        "confident_selection_count": class_counts.get("confident", 0),
        "low_confidence_selection_count": class_counts.get("low_confidence", 0),
        "diagnostic_only_selection_count": class_counts.get("diagnostic_only", 0),
        "policy_violation_count": class_counts.get("policy_violation", 0),
        "confident_coverage_rate": class_counts.get("confident", 0) / max(1, len(sample_rows)),
        "low_confidence_rate": class_counts.get("low_confidence", 0) / max(1, len(sample_rows)),
        "diagnostic_only_rate": class_counts.get("diagnostic_only", 0) / max(1, len(sample_rows)),
        "policy_violation_rate": class_counts.get("policy_violation", 0) / max(1, len(sample_rows)),
        "confident_selected_positive_rate": confident_positive / max(1, len(confident)),
        "class_counts": dict(class_counts),
    }
    decision = decide_v41c(summary, min_confident_coverage=min_confident_coverage)

    ensure_dir(output_run_dir / "data" / "rewards")
    ensure_dir(output_run_dir / "tables")
    ensure_dir(output_run_dir / "analysis")
    ensure_dir(output_run_dir / "logs")
    write_jsonl(output_run_dir / "data" / "rewards" / "candidate_scores_selector_v41c.jsonl", score_rows)
    # Compatibility aliases for existing review packet tooling.
    write_jsonl(output_run_dir / "data" / "rewards" / "candidate_scores_selector_v41.jsonl", score_rows)
    write_jsonl(output_run_dir / "data" / "rewards" / "candidate_scores.jsonl", score_rows)
    write_csv_dicts(output_run_dir / "tables" / "constrained_selector_by_sample.csv", sample_rows)
    write_csv_dicts(output_run_dir / "tables" / "constrained_selector_by_candidate.csv", score_rows)
    report = {
        "ok": True,
        "created_at_utc": _utc_now(),
        "source_run_dir": str(source_run_dir),
        "selector_run_dir": str(selector_run_dir),
        "score_path": str(score_path),
        "uses_label_for_selection": False,
        "uses_future_return_for_selection": False,
        "allow_dpo_sft": False,
        "min_confident_coverage": min_confident_coverage,
        "summary": summary,
        "decision": decision,
    }
    write_json(output_run_dir / "analysis" / "constrained_selector_v41c.json", report)
    _write_md(output_run_dir / "analysis" / "constrained_selector_v41c.md", report, sample_rows)
    write_json(
        output_run_dir / "logs" / "run_manifest.json",
        {
            "run_type": "constrained_selector_v41c",
            "source_run_dir": str(source_run_dir),
            "selector_run_dir": str(selector_run_dir),
            "output_run_dir": str(output_run_dir),
            "uses_label_for_selection": False,
            "allow_dpo_sft": False,
            "decision": decision["decision"],
            "created_at_utc": report["created_at_utc"],
        },
    )
    return report


def decide_v41c(summary: dict[str, Any], min_confident_coverage: float = 0.75) -> dict[str, Any]:
    if summary["policy_violation_count"] > 0:
        return {
            "decision": FAILED,
            "reason": "constrained_selector_still_has_policy_violations",
            "allow_next_stage_plan": False,
            "allow_stage64_plan": False,
            "allow_dpo_sft": False,
        }
    if (
        summary["confident_coverage_rate"] >= min_confident_coverage
        and summary["diagnostic_only_rate"] <= 0.25
        and 0.20 <= summary["confident_selected_positive_rate"] <= 0.80
    ):
        return {
            "decision": READY,
            "reason": "constrained_selector_passes_risk_coverage_gate",
            "allow_next_stage_plan": True,
            "allow_stage64_plan": True,
            "allow_dpo_sft": False,
        }
    return {
        "decision": NEEDS_OBJECTIVE,
        "reason": "constrained_selector_has_low_confident_coverage_or_action_imbalance",
        "allow_next_stage_plan": False,
        "allow_stage64_plan": False,
        "allow_dpo_sft": False,
    }


def _write_md(path: Path, report: dict[str, Any], sample_rows: list[dict[str, Any]]) -> None:
    summary = report["summary"]
    decision = report["decision"]
    lines = [
        "# Constrained Selector V4.1c",
        "",
        "V4.1c là selector post-hoc label-free: evidence-status/eligibility là hard tier, reward/proxy/CF chỉ dùng làm tie-break trong cùng tier.",
        "",
        f"- Source run: `{report['source_run_dir']}`",
        f"- Selector input run: `{report['selector_run_dir']}`",
        f"- Decision: `{decision['decision']}`",
        f"- Reason: {decision['reason']}",
        f"- Allow next stage plan: `{decision.get('allow_next_stage_plan', decision['allow_stage64_plan'])}`",
        f"- Allow Stage64 plan: `{decision['allow_stage64_plan']}`",
        f"- Allow DPO/SFT: `{decision['allow_dpo_sft']}`",
        "",
        "## Risk-Coverage",
        f"- Candidates scored: {summary['candidates']}",
        f"- Samples: {summary['samples']}",
        f"- Confident selections: {summary['confident_selection_count']} ({summary['confident_coverage_rate']:.4f})",
        f"- Low-confidence selections: {summary['low_confidence_selection_count']} ({summary['low_confidence_rate']:.4f})",
        f"- Diagnostic-only selections: {summary['diagnostic_only_selection_count']} ({summary['diagnostic_only_rate']:.4f})",
        f"- Policy violations: {summary['policy_violation_count']} ({summary['policy_violation_rate']:.4f})",
        f"- Confident selected Positive rate: {summary['confident_selected_positive_rate']:.4f}",
        "",
        "## Selected Samples",
        "| sample_id | candidate | state | pred | status | class | reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in sample_rows:
        safe = {key: str(value).replace("|", "/") for key, value in row.items()}
        lines.append(
            "| {sample_id} | {selected_candidate_id} | {sample_selector_state} | {selected_prediction} | {selected_evidence_status} | {selector_confidence_class} | {selector_confidence_reason} |".format(
                **safe
            )
        )
    lines.extend(
        [
            "",
            "## Reviewer Note",
            "",
            "Nếu decision không pass risk-coverage, không được scale stage kế tiếp. Nếu pass, đây vẫn chỉ là staged validation; chưa Full512 trực tiếp và chưa DPO/SFT.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_run_dir", required=True)
    parser.add_argument("--selector_run_dir", required=True)
    parser.add_argument("--output_run_dir", required=True)
    parser.add_argument("--min_confident_coverage", type=float, default=0.75)
    args = parser.parse_args()
    report = materialize_constrained_scores(
        Path(args.source_run_dir).resolve(),
        Path(args.selector_run_dir).resolve(),
        Path(args.output_run_dir).resolve(),
        min_confident_coverage=args.min_confident_coverage,
    )
    print(json.dumps({"ok": True, "decision": report["decision"], "output_run_dir": args.output_run_dir}, indent=2))


if __name__ == "__main__":
    main()
