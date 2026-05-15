#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from cfflow.reward.evidence_contract import (
    candidate_contract_effective_status,
    candidate_contract_flags,
    reward_readiness_v4,
    sample_feasibility_state,
)
from cfflow.utils.config import resolve_path
from cfflow.utils.io import ensure_dir, read_json, read_jsonl, write_csv_dicts, write_json, write_jsonl


DEFAULT_SOURCE_RUN = "outputs/runs/full64_action_balanced_json_protocol_v2_candidate_contract_v3_lobexp_qwen"
DEFAULT_OUTPUT_RUN = "outputs/runs/full64_action_balanced_json_protocol_v2_reward_readiness_v5_lobexp_qwen"

DATA_FILES_TO_COPY = [
    "data/processed/fin_samples.jsonl",
    "data/candidates/candidates.jsonl",
    "data/counterfactuals/counterfactuals.jsonl",
    "data/rewards/evidence_action_scores.jsonl",
    "data/rewards/counterfactual_proxy_scores.jsonl",
    "data/rewards/proxy_scores.jsonl",
    "[HIDDEN_STATE_ARTIFACT_REDACTED]",
    "data/rewards/candidate_scores.jsonl",
    "logs/gpu_recovery.json",
    "logs/full_runtime.json",
    "[MODEL_CACHE_LOG_REDACTED]",
    "logs/data_protocol_v2_summary.json",
]


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _copy_file(source_run: Path, output_run: Path, rel: str) -> None:
    src = source_run / rel
    if not src.exists():
        return
    dst = output_run / rel
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def _copy_artifacts(source_run: Path, output_run: Path) -> None:
    for rel in DATA_FILES_TO_COPY:
        _copy_file(source_run, output_run, rel)


def _selected_thresholds(calibration: dict[str, Any], view_name: str) -> dict[str, Any]:
    views = calibration.get("views") if isinstance(calibration.get("views"), dict) else {}
    selected = views.get(view_name)
    if not isinstance(selected, dict) or not selected:
        selected = calibration.get("selected_operating_point")
    if not isinstance(selected, dict) or not selected:
        raise ValueError("Calibration V5 chưa có risk-control/selected operating point hợp lệ.")
    return {
        "confident_margin": float(selected["evidence_margin_threshold"]),
        "min_abs_gap": float(selected["min_abs_gap"]),
        "min_rel_gap": float(selected["min_rel_gap"]),
        "min_conflicting_cf_types": int(selected["min_conflicting_cf_types"]),
        "view_name": view_name,
    }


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


def _candidate_effective_rows(samples: dict[str, dict[str, Any]], candidates: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        sample_id = str(cand.get("sample_id", ""))
        sample = samples.get(sample_id, {})
        flags = candidate_contract_flags(cand, sample)
        effective = candidate_contract_effective_status(cand, flags)
        grouped[sample_id].append(
            {
                "sample_id": sample_id,
                "candidate_id": cand.get("candidate_id"),
                "prediction": cand.get("prediction"),
                "contract_invalid": flags["candidate_contract_invalid"],
                "raw_contract_invalid": effective["raw_contract_invalid"],
                "contract_effective_status": effective["contract_effective_status"],
                "selector_eligible": effective["selector_eligible"],
                "repair_required": effective["repair_required"],
                "contract_effective_reason": effective["contract_effective_reason"],
            }
        )
    return grouped


def _v5_sample_rows(
    samples: dict[str, dict[str, Any]],
    candidates: list[dict[str, Any]],
    reward_v5: dict[str, dict[str, Any]],
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    grouped = _candidate_effective_rows(samples, candidates)
    rows: list[dict[str, Any]] = []
    for sample_id, sample in samples.items():
        reward_info = reward_v5.get(sample_id, {})
        compatibility_reward = {
            **reward_info,
            "reward_state_v2": reward_info.get("reward_state_v2", ""),
            "reward_conflict_v2": reward_info.get("reward_conflict_v4", False),
        }
        feasibility = sample_feasibility_state(grouped.get(sample_id, []), compatibility_reward)
        reward_state = str(reward_info.get("reward_state_v4", "missing"))
        row = {
            "sample_id": sample_id,
            "ticker": sample.get("ticker", ""),
            "split": sample.get("split", ""),
            **feasibility,
            "reward_state_v5": reward_state,
            "reward_readiness_reason_v5": reward_info.get("reward_readiness_reason_v4", ""),
            "reward_conflict_v5": bool(reward_info.get("reward_conflict_v4", False)),
            "reward_v5_view": thresholds["view_name"],
            "reward_v5_risk_control": thresholds["view_name"] == "risk_control_view",
            "evidence_pred_v5": reward_info.get("evidence_pred", ""),
            "evidence_margin_v5": reward_info.get("evidence_margin", 0.0),
            "aligned_evidence_shift_mean_v5": reward_info.get("aligned_evidence_shift_mean_v4", 0.0),
            "opposite_evidence_shift_mean_v5": reward_info.get("opposite_evidence_shift_mean_v4", 0.0),
            "cf_gap_opposite_minus_aligned_v5": reward_info.get("cf_gap_opposite_minus_aligned_v4", 0.0),
            "cf_relative_gap_v5": reward_info.get("cf_relative_gap_v4", 0.0),
            "conflicting_cf_type_count_v5": reward_info.get("conflicting_cf_type_count_v4", 0),
            "aligned_evidence_channels_v5": reward_info.get("aligned_evidence_channels_v4", []),
            "opposite_evidence_channels_v5": reward_info.get("opposite_evidence_channels_v4", []),
            "reward_readiness_v5_calibrated": True,
            "v5_confident_margin": thresholds["confident_margin"],
            "v5_min_abs_gap": thresholds["min_abs_gap"],
            "v5_min_rel_gap": thresholds["min_rel_gap"],
            "v5_min_conflicting_cf_types": thresholds["min_conflicting_cf_types"],
        }
        rows.append(row)
    return rows


def _write_jsonl_rows(path: Path, sample_rows: list[dict[str, Any]]) -> None:
    rows = []
    for row in sample_rows:
        rows.append(
            {
                key: value
                for key, value in row.items()
                if key.startswith("reward_")
                or key.startswith("evidence_")
                or key.startswith("aligned_")
                or key.startswith("opposite_")
                or key.startswith("cf_")
                or key.startswith("conflicting_")
                or key in {"sample_id", "ticker", "split", "sample_selector_state"}
            }
        )
    write_jsonl(path, rows)


def _decision(summary: dict[str, Any]) -> str:
    if int(summary.get("reward_hard_conflict_samples_v5", 0) or 0) > 0:
        return "reward_v5_conflict_blocked"
    if float(summary.get("selector_confident_coverage_v5", 0.0) or 0.0) < 0.70:
        return "reward_v5_low_coverage_report_only"
    if float(summary.get("abstain_or_diagnostic_only_rate_v5", 1.0) or 1.0) > 0.30:
        return "reward_v5_high_abstain_report_only"
    return "reward_v5_ready_for_selector_plan"


def _write_md(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Reward Readiness V5 Applied View",
        "",
        "View này materialize risk-control reward. Nó không gọi LLM, không dùng label/future return, và không bật DPO/SFT.",
        "",
        f"- Source run: `{summary['source_run_dir']}`",
        f"- Output run: `{summary['output_run_dir']}`",
        f"- Calibration file: `{summary['calibration_file']}`",
        f"- Decision: `{summary['decision']}`",
        f"- Samples: {summary['samples']}",
        f"- Candidates: {summary['candidates']}",
        f"- Reward V5 states: `{summary['reward_state_counts_v5']}`",
        f"- Selector-ready samples: {summary['selector_ready_samples_v5']}/{summary['samples']} ({summary['selector_confident_coverage_v5']:.4f})",
        f"- Diagnostic-only samples: {summary['reward_uncertain_diagnostic_only_samples_v5']}/{summary['samples']} ({summary['abstain_or_diagnostic_only_rate_v5']:.4f})",
        f"- Hard conflicts: {summary['reward_hard_conflict_samples_v5']}/{summary['samples']}",
        f"- allow_dpo_sft: `{summary['allow_dpo_sft']}`",
        "",
        "## Thresholds",
        f"- view_name: `{summary['thresholds']['view_name']}`",
        f"- confident_margin: `{summary['thresholds']['confident_margin']}`",
        f"- min_abs_gap: `{summary['thresholds']['min_abs_gap']}`",
        f"- min_rel_gap: `{summary['thresholds']['min_rel_gap']}`",
        f"- min_conflicting_cf_types: `{summary['thresholds']['min_conflicting_cf_types']}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _update_manifest(source_run: Path, output_run: Path, summary: dict[str, Any]) -> None:
    source_manifest = read_json(source_run / "logs" / "run_manifest.json", default={}) or {}
    artifacts = dict(source_manifest.get("artifacts", {})) if isinstance(source_manifest.get("artifacts", {}), dict) else {}
    artifacts.update(
        {
            "samples": str(output_run / "data" / "processed" / "fin_samples.jsonl"),
            "candidates": str(output_run / "data" / "candidates" / "candidates.jsonl"),
            "evidence_action_scores": str(output_run / "data" / "rewards" / "evidence_action_scores.jsonl"),
            "counterfactual_proxy_scores": str(output_run / "data" / "rewards" / "counterfactual_proxy_scores.jsonl"),
            "reward_readiness_v5_by_sample": str(output_run / "data" / "rewards" / "reward_readiness_v5_by_sample.jsonl"),
        }
    )
    manifest = dict(source_manifest)
    manifest.update(
        {
            "run_id": output_run.name,
            "run_dir": str(output_run),
            "source_run_dir": str(source_run),
            "derived_view": "reward_readiness_v5_risk_control",
            "materialized_at": datetime.now(timezone.utc).isoformat(),
            "command": "scripts/91_apply_reward_readiness_v5.py",
            "allow_api_teacher": False,
            "allow_dpo_sft": False,
            "uses_label_for_selection": False,
            "uses_future_return_for_selection": False,
            "artifacts": artifacts,
            "reward_readiness_v5": {
                "thresholds": summary.get("thresholds", {}),
                "decision": summary.get("decision"),
                "calibration_file": summary.get("calibration_file"),
            },
        }
    )
    ensure_dir(output_run / "logs")
    write_json(output_run / "logs" / "run_manifest.json", manifest)


def apply_v5(
    source_run: Path,
    output_run: Path,
    calibration_file: Path | None = None,
    *,
    view_name: str = "risk_control_view",
    overwrite: bool = False,
) -> dict[str, Any]:
    source_run = resolve_path(source_run)
    output_run = resolve_path(output_run)
    if not source_run.exists():
        raise FileNotFoundError(f"Không thấy source_run_dir: {source_run}")
    if calibration_file is None:
        calibration_file = source_run / "analysis" / "reward_readiness_v5_calibration.json"
    calibration_file = resolve_path(calibration_file)
    calibration = read_json(calibration_file, default={}) or {}
    thresholds = _selected_thresholds(calibration, view_name)
    if output_run.exists():
        if not overwrite:
            raise FileExistsError(f"Output run đã tồn tại, dùng --overwrite nếu muốn tạo lại: {output_run}")
        shutil.rmtree(output_run)
    ensure_dir(output_run)
    _copy_artifacts(source_run, output_run)
    samples, candidates, evidence_rows, cf_rows = _load_rows(output_run)
    reward_v5 = reward_readiness_v4(
        candidates,
        evidence_rows,
        cf_rows,
        confident_margin=thresholds["confident_margin"],
        min_abs_gap=thresholds["min_abs_gap"],
        min_rel_gap=thresholds["min_rel_gap"],
        min_conflicting_cf_types=thresholds["min_conflicting_cf_types"],
    )
    sample_rows = _v5_sample_rows(samples, candidates, reward_v5, thresholds)
    state_counts = Counter(str(row.get("reward_state_v5", "missing")) for row in sample_rows)
    sample_state_counts = Counter(str(row.get("sample_selector_state", "missing")) for row in sample_rows)
    n_samples = len(sample_rows)
    selector_ready = sum(1 for row in sample_rows if row.get("sample_selector_state") == "selector_ready")
    diagnostic = sum(1 for row in sample_rows if row.get("sample_selector_state") == "reward_uncertain_diagnostic_only")
    conflicts = sum(1 for row in sample_rows if _bool(row.get("reward_conflict_v5")))
    summary = {
        "source_run_dir": str(source_run),
        "output_run_dir": str(output_run),
        "calibration_file": str(calibration_file),
        "samples": n_samples,
        "candidates": len(candidates),
        "thresholds": thresholds,
        "reward_state_counts_v5": dict(state_counts),
        "sample_selector_state_counts_v5": dict(sample_state_counts),
        "selector_ready_samples_v5": selector_ready,
        "reward_uncertain_diagnostic_only_samples_v5": diagnostic,
        "reward_hard_conflict_samples_v5": conflicts,
        "selector_confident_coverage_v5": selector_ready / max(1, n_samples),
        "abstain_or_diagnostic_only_rate_v5": diagnostic / max(1, n_samples),
        "label_free": True,
        "uses_label_for_selection": False,
        "uses_future_return_for_selection": False,
        "allow_api_teacher": False,
        "allow_dpo_sft": False,
    }
    summary["decision"] = _decision(summary)
    summary["selector_allowed_next"] = summary["decision"] == "reward_v5_ready_for_selector_plan"

    analysis_dir = ensure_dir(output_run / "analysis")
    table_dir = ensure_dir(output_run / "tables")
    _write_jsonl_rows(output_run / "data" / "rewards" / "reward_readiness_v5_by_sample.jsonl", sample_rows)
    write_csv_dicts(table_dir / "reward_readiness_v5_by_sample.csv", sample_rows)
    write_csv_dicts(table_dir / "pre_selector_feasibility_by_sample.csv", sample_rows)
    write_json(analysis_dir / "reward_readiness_v5_applied.json", {**summary, "sample_rows": sample_rows})
    _write_md(analysis_dir / "reward_readiness_v5_applied.md", summary)
    write_json(output_run / "logs" / "reward_readiness_v5_summary.json", summary)
    _update_manifest(source_run, output_run, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_run_dir", default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output_run_dir", default=DEFAULT_OUTPUT_RUN)
    parser.add_argument("--calibration_file", default=None)
    parser.add_argument("--view_name", default="risk_control_view")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = apply_v5(
        resolve_path(args.source_run_dir),
        resolve_path(args.output_run_dir),
        resolve_path(args.calibration_file) if args.calibration_file else None,
        view_name=args.view_name,
        overwrite=args.overwrite,
    )
    print(
        "Reward Readiness V5 applied: "
        f"output={summary['output_run_dir']} "
        f"decision={summary['decision']} "
        f"states={summary['reward_state_counts_v5']} "
        f"selector_ready={summary['selector_ready_samples_v5']} "
        f"diagnostic={summary['reward_uncertain_diagnostic_only_samples_v5']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
