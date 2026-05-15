#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from cfflow.reward.evidence_contract import reward_readiness_v4
from cfflow.utils.config import resolve_path
from cfflow.utils.io import ensure_dir, read_jsonl, write_csv_dicts, write_json


DEFAULT_RUN_DIR = "outputs/runs/full64_action_balanced_json_protocol_v2_candidate_contract_v3_lobexp_qwen"


def _parse_float_grid(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _parse_int_grid(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _rate(num: int, denom: int) -> float:
    return num / max(1, denom)


def _load_rows(run_dir: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    samples = {
        str(row.get("sample_id")): row
        for row in read_jsonl(run_dir / "data" / "processed" / "fin_samples.jsonl")
        if row.get("sample_id") is not None
    }
    candidates = read_jsonl(run_dir / "data" / "candidates" / "candidates.jsonl")
    evidence_rows = read_jsonl(run_dir / "data" / "rewards" / "evidence_action_scores.jsonl")
    cf_rows = read_jsonl(run_dir / "data" / "rewards" / "counterfactual_proxy_scores.jsonl")
    return samples, candidates, evidence_rows, cf_rows


def _sample_ids_by_scope(samples: dict[str, dict[str, Any]]) -> tuple[set[str], set[str], set[str]]:
    all_ids = set(samples)
    calibration_ids = {
        sample_id
        for sample_id, row in samples.items()
        if str(row.get("split", "")).strip().lower() not in {"test", "heldout"}
    }
    heldout_ids = all_ids - calibration_ids
    return all_ids, calibration_ids, heldout_ids


def _summarize_states(states: dict[str, dict[str, Any]], sample_ids: set[str], prefix: str) -> dict[str, Any]:
    scoped = [states.get(sample_id, {}) for sample_id in sorted(sample_ids)]
    state_counts = Counter(str(row.get("reward_state_v4", "missing")) for row in scoped)
    reason_counts = Counter(str(row.get("reward_readiness_reason_v4", "missing")) for row in scoped)
    n = len(scoped)
    consistent = state_counts.get("reward_consistent", 0)
    conflict = sum(count for state, count in state_counts.items() if state.startswith("reward_conflict"))
    uncertain = sum(count for state, count in state_counts.items() if state.startswith("reward_uncertain"))
    return {
        f"{prefix}_samples": n,
        f"{prefix}_consistent": consistent,
        f"{prefix}_uncertain": uncertain,
        f"{prefix}_hard_conflict": conflict,
        f"{prefix}_coverage_rate": _rate(consistent, n),
        f"{prefix}_uncertain_rate": _rate(uncertain, n),
        f"{prefix}_hard_conflict_rate": _rate(conflict, n),
        f"{prefix}_state_counts_v5": dict(state_counts),
        f"{prefix}_reason_counts_v5": dict(reason_counts),
    }


def _select_high_coverage(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return sorted(
        rows,
        key=lambda row: (
            float(row.get("calibration_coverage_rate", 0.0)),
            -float(row.get("calibration_hard_conflict_rate", 1.0)),
            -float(row.get("calibration_uncertain_rate", 1.0)),
            -float(row.get("evidence_margin_threshold", 0.0)),
            float(row.get("min_abs_gap", 0.0)),
            float(row.get("min_rel_gap", 0.0)),
        ),
        reverse=True,
    )[0]


def _select_strict_zero(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [row for row in rows if int(row.get("calibration_hard_conflict", 1) or 0) == 0]
    if not valid:
        return None
    return sorted(
        valid,
        key=lambda row: (
            float(row.get("calibration_coverage_rate", 0.0)),
            -float(row.get("calibration_uncertain_rate", 1.0)),
            -float(row.get("evidence_margin_threshold", 0.0)),
            float(row.get("min_abs_gap", 0.0)),
            float(row.get("min_rel_gap", 0.0)),
        ),
        reverse=True,
    )[0]


def _decision(
    strict_zero: dict[str, Any] | None,
    *,
    has_calibration_split: bool,
    min_reportable_coverage: float,
    max_diagnostic_rate: float,
) -> str:
    if not has_calibration_split:
        return "reward_v5_needs_train_dev_calibration_split"
    if strict_zero is None:
        return "reward_v5_no_zero_conflict_operating_point"
    if float(strict_zero.get("calibration_coverage_rate", 0.0)) < min_reportable_coverage:
        return "reward_v5_low_coverage_requires_evidence_or_cf_repair"
    if float(strict_zero.get("calibration_uncertain_rate", 1.0)) > max_diagnostic_rate:
        return "reward_v5_diagnostic_rate_too_high"
    return "reward_v5_risk_control_ready"


def _write_md(path: Path, report: dict[str, Any]) -> None:
    views = report.get("views") or {}
    selected = views.get("risk_control_view") or {}
    strict_zero = views.get("strict_zero_conflict_view") or {}
    high_cov = views.get("high_coverage_exploratory_view") or {}
    lines = [
        "# Reward Readiness V5 Risk-Control Calibration",
        "",
        "V5 không cố nới threshold để pass. Nó tách rõ high-coverage exploratory view và strict zero-conflict view, rồi chọn risk-control view bằng train/dev-only calibration.",
        "",
        f"- Run dir: `{report['run_dir']}`",
        f"- Samples: {report['samples']}",
        f"- Candidates: {report['candidates']}",
        f"- Calibration samples: {report['calibration_samples']}",
        f"- Heldout/test samples: {report['heldout_samples']}",
        f"- Decision: `{report['decision']}`",
        f"- Uses test for calibration: `{report['uses_test_for_calibration']}`",
        f"- allow_dpo_sft: `{report['allow_dpo_sft']}`",
        "",
        "## High-Coverage Exploratory View",
        f"- coverage: `{float(high_cov.get('calibration_coverage_rate', 0.0)):.4f}`",
        f"- hard_conflict: `{high_cov.get('calibration_hard_conflict', 'none')}`",
        f"- paper_safe: `false` nếu hard conflict > 0.",
        "",
        "## Strict Zero-Conflict View",
        f"- coverage: `{float(strict_zero.get('calibration_coverage_rate', 0.0)):.4f}`",
        f"- diagnostic/abstain: `{float(strict_zero.get('calibration_uncertain_rate', 1.0)):.4f}`",
        f"- hard_conflict: `{strict_zero.get('calibration_hard_conflict', 'none')}`",
        "",
        "## Risk-Control View",
    ]
    if selected:
        lines.extend(
            [
                f"- evidence_margin_threshold: `{selected['evidence_margin_threshold']}`",
                f"- min_abs_gap: `{selected['min_abs_gap']}`",
                f"- min_rel_gap: `{selected['min_rel_gap']}`",
                f"- min_conflicting_cf_types: `{selected['min_conflicting_cf_types']}`",
                f"- calibration coverage: `{selected['calibration_coverage_rate']:.4f}`",
                f"- heldout coverage: `{selected.get('heldout_coverage_rate', 0.0):.4f}`",
                f"- all-sample coverage: `{selected.get('all_coverage_rate', 0.0):.4f}`",
            ]
        )
    else:
        lines.append("- Không có risk-control view đủ điều kiện reportable.")
    lines.extend(
        [
            "",
            "## Gate",
            f"- min_reportable_coverage: {report['min_reportable_coverage']}",
            f"- max_diagnostic_rate: {report['max_diagnostic_rate']}",
            "",
            "## EMNLP Interpretation",
            "- Đây là selective/risk-coverage protocol: abstain là hành vi chính thức, không phải lỗi che giấu.",
            "- High-coverage view chỉ dùng exploratory nếu còn conflict.",
            "- Strict zero-conflict view là paper-safe hơn, nhưng phải báo coverage trung thực.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def calibrate(
    run_dir: Path,
    *,
    evidence_margin_grid: list[float],
    min_abs_gap_grid: list[float],
    min_rel_gap_grid: list[float],
    min_cf_type_grid: list[int],
    min_reportable_coverage: float = 0.70,
    max_diagnostic_rate: float = 0.30,
) -> dict[str, Any]:
    run_dir = resolve_path(run_dir)
    samples, candidates, evidence_rows, cf_rows = _load_rows(run_dir)
    all_ids, calibration_ids, heldout_ids = _sample_ids_by_scope(samples)
    has_calibration_split = bool(calibration_ids) and calibration_ids != all_ids
    rows: list[dict[str, Any]] = []
    for margin in evidence_margin_grid:
        for min_abs_gap in min_abs_gap_grid:
            for min_rel_gap in min_rel_gap_grid:
                for min_cf_types in min_cf_type_grid:
                    states = reward_readiness_v4(
                        candidates,
                        evidence_rows,
                        cf_rows,
                        confident_margin=margin,
                        min_abs_gap=min_abs_gap,
                        min_rel_gap=min_rel_gap,
                        min_conflicting_cf_types=min_cf_types,
                    )
                    row: dict[str, Any] = {
                        "evidence_margin_threshold": margin,
                        "min_abs_gap": min_abs_gap,
                        "min_rel_gap": min_rel_gap,
                        "min_conflicting_cf_types": min_cf_types,
                    }
                    row.update(_summarize_states(states, calibration_ids, "calibration"))
                    row.update(_summarize_states(states, heldout_ids, "heldout"))
                    row.update(_summarize_states(states, all_ids, "all"))
                    row["strict_zero_conflict_candidate"] = int(row["calibration_hard_conflict"]) == 0
                    row["risk_control_gate_pass"] = (
                        row["strict_zero_conflict_candidate"]
                        and float(row["calibration_coverage_rate"]) >= min_reportable_coverage
                        and float(row["calibration_uncertain_rate"]) <= max_diagnostic_rate
                    )
                    rows.append(row)
    high_cov = _select_high_coverage(rows)
    strict_zero = _select_strict_zero(rows)
    decision = _decision(
        strict_zero,
        has_calibration_split=has_calibration_split,
        min_reportable_coverage=min_reportable_coverage,
        max_diagnostic_rate=max_diagnostic_rate,
    )
    risk_control = strict_zero if decision == "reward_v5_risk_control_ready" else None
    report = {
        "run_dir": str(run_dir),
        "samples": len(samples),
        "candidates": len(candidates),
        "evidence_action_rows": len(evidence_rows),
        "counterfactual_proxy_rows": len(cf_rows),
        "calibration_samples": len(calibration_ids),
        "heldout_samples": len(heldout_ids),
        "calibration_split_policy": "train_dev_only_exclude_test_heldout",
        "uses_test_for_calibration": False,
        "uses_label_for_selection": False,
        "uses_future_return_for_selection": False,
        "label_free": True,
        "allow_api_teacher": False,
        "allow_dpo_sft": False,
        "min_reportable_coverage": min_reportable_coverage,
        "max_diagnostic_rate": max_diagnostic_rate,
        "grid": {
            "evidence_margin_threshold": evidence_margin_grid,
            "min_abs_gap": min_abs_gap_grid,
            "min_rel_gap": min_rel_gap_grid,
            "min_conflicting_cf_types": min_cf_type_grid,
        },
        "views": {
            "high_coverage_exploratory_view": high_cov,
            "strict_zero_conflict_view": strict_zero,
            "risk_control_view": risk_control,
        },
        "selected_operating_point": risk_control,
        "decision": decision,
        "selector_allowed_next": decision == "reward_v5_risk_control_ready",
        "selection_rule": (
            "train/dev-only risk-control: report high-coverage exploratory, then select the highest-coverage "
            "zero-conflict operating point if it reaches min reportable coverage and diagnostic-rate gates"
        ),
    }
    analysis_dir = ensure_dir(run_dir / "analysis")
    table_dir = ensure_dir(run_dir / "tables")
    write_csv_dicts(table_dir / "reward_readiness_v5_risk_coverage.csv", rows)
    write_json(analysis_dir / "reward_readiness_v5_calibration.json", {**report, "risk_coverage_rows": rows})
    _write_md(analysis_dir / "reward_readiness_v5_calibration.md", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--evidence_margin_grid", default="0.05,0.10,0.15,0.20,0.25")
    parser.add_argument("--min_abs_gap_grid", default="0.01,0.02,0.03,0.04,0.05")
    parser.add_argument("--min_rel_gap_grid", default="0.25,0.50,0.75")
    parser.add_argument("--min_cf_type_grid", default="1,2")
    parser.add_argument("--min_reportable_coverage", type=float, default=0.70)
    parser.add_argument("--max_diagnostic_rate", type=float, default=0.30)
    args = parser.parse_args()
    report = calibrate(
        resolve_path(args.run_dir),
        evidence_margin_grid=_parse_float_grid(args.evidence_margin_grid),
        min_abs_gap_grid=_parse_float_grid(args.min_abs_gap_grid),
        min_rel_gap_grid=_parse_float_grid(args.min_rel_gap_grid),
        min_cf_type_grid=_parse_int_grid(args.min_cf_type_grid),
        min_reportable_coverage=args.min_reportable_coverage,
        max_diagnostic_rate=args.max_diagnostic_rate,
    )
    view = report.get("views", {}).get("risk_control_view") or {}
    print(
        "Reward Readiness V5 calibration: "
        f"decision={report['decision']} "
        f"selected_margin={view.get('evidence_margin_threshold', 'none')} "
        f"selected_min_abs_gap={view.get('min_abs_gap', 'none')} "
        f"calibration_coverage={view.get('calibration_coverage_rate', 0.0):.4f} "
        f"uses_test_for_calibration={report['uses_test_for_calibration']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
