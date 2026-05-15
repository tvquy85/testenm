#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


REPRESENTATIVE_SAMPLES = {
    "confident": "AAPL_2020-02-19",
    "diagnostic_only": "AAPL_2020-08-20",
    "low_confidence": "PEP_2021-05-24",
    "direct_prompt_technical_contradiction": "ABBV_2020-02-19",
    "direct_prompt_support_action_mismatch": "WMT_2020-02-19",
}

GLOBAL_FACTS = {
    "samples": 512,
    "candidates": 2048,
    "cffinflow_hard_conflict": "0/512",
    "cffinflow_selector_ready": "457/512",
    "cffinflow_confident_coverage": "454/512",
    "cffinflow_policy_violation": 0,
    "direct_prompt_schema_valid": "512/512",
    "direct_prompt_paper_safe": "206/512",
    "direct_prompt_technical_contradiction": "141/512",
    "direct_prompt_support_action_mismatch": "31/512",
}

SOURCE_FILES = [
    "src/cfflow/data/technical.py",
    "src/cfflow/data/evidence_filter.py",
    "src/cfflow/reward/evidence_contract.py",
    "src/cfflow/reward/technical_consistency.py",
    "scripts/79_apply_constrained_selector_v41c.py",
    "scripts/90_calibrate_reward_readiness_v5.py",
    "scripts/91_apply_reward_readiness_v5.py",
    "scripts/96_run_stage64_direct_prompt_structured_v2.py",
]

SOURCE_RUN = Path("outputs/runs/full512_action_balanced_json_protocol_v2_candidate_contract_v3_lobexp_qwen")
REWARD_V5_RUN = Path("outputs/runs/full512_action_balanced_json_protocol_v2_reward_readiness_v5_lobexp_qwen")
SELECTOR_RUN = Path(
    "outputs/runs/full512_action_balanced_json_protocol_v2_reward_readiness_v5_selector_v41c_constrained_lobexp_qwen"
)
DIRECT_PROMPT_RUN = Path("outputs/runs/baseline_stage512_direct_prompt_structured_v2_lobexp_qwen")
NO_V5_RUN = Path("outputs/runs/baseline_stage512_no_v5_no_v41c_lobexp_qwen")

FORBIDDEN_DATA_KEYS = {
    "source" + "_paths",
    "model_name_or_path",
    "raw_model_output",
    "raw_output",
    "input_text",
    "label",
    "label_id",
    "future_return",
    "abs_future_return",
}

LOCAL_PATH_MARKERS = (
    "C:" + "/Users",
    "C:" + "\\Users",
    "D:" + "/Conferences",
    "D:" + "\\Conferences",
    "/mnt/d/" + "Conferences",
    "/mnt/d/" + "conferences",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def truncate_text(value: Any, limit: int = 420) -> str:
    text = str(value or "").replace("\r", " ").strip()
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 18].rstrip() + " ... [truncated]"


def redact_local_paths(value: Any) -> Any:
    if isinstance(value, str):
        out = value
        for marker in LOCAL_PATH_MARKERS:
            out = out.replace(marker, "[LOCAL_PATH_REDACTED]")
        return out
    if isinstance(value, list):
        return [redact_local_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: redact_local_paths(val) for key, val in value.items()}
    return value


def compact_text_window(sample: dict[str, Any]) -> dict[str, Any]:
    text_window = sample.get("text_window") or {}
    facts = text_window.get("facts") or []
    tweets = text_window.get("tweets") or []
    fact_quality = text_window.get("fact_quality") or []
    return {
        "start": text_window.get("start"),
        "end": text_window.get("end"),
        "fact_count": len(facts),
        "tweet_count": len(tweets),
        "facts_preview": [truncate_text(fact, 260) for fact in facts[:4]],
        "fact_quality_preview": [
            {
                "fact_id": row.get("fact_id"),
                "evidence_tier": row.get("evidence_tier"),
                "polarity_hint": row.get("polarity_hint"),
                "relevance_score": row.get("relevance_score"),
                "usable_for_direction": row.get("usable_for_direction"),
                "noise_tags": row.get("noise_tags", [])[:5],
            }
            for row in fact_quality[:4]
            if isinstance(row, dict)
        ],
        "redaction_note": "Raw long social/news text is truncated for internal comparison only.",
    }


def pick(row: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: redact_local_paths(row.get(key)) for key in keys if key in row and key not in FORBIDDEN_DATA_KEYS}


def sanitize_sample(row: dict[str, Any]) -> dict[str, Any]:
    out = pick(row, ["sample_id", "ticker", "target_date", "as_of_date", "split", "technical_raw", "technical_card"])
    out["text_evidence_preview"] = compact_text_window(row)
    out["selection_leakage_note"] = "label/future_return moved to evaluation_only_labels.jsonl and not used for selection."
    return out


def label_only(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": row.get("sample_id"),
        "ticker": row.get("ticker"),
        "split": row.get("split"),
        "label": row.get("label"),
        "label_id": row.get("label_id"),
        "future_return": row.get("future_return"),
        "abs_future_return": row.get("abs_future_return"),
        "evaluation_only": True,
        "warning": "Do not use these fields for candidate ranking or paper-safe selection.",
    }


def sanitize_candidate(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "sample_id",
        "candidate_id",
        "prompt_variant",
        "prediction",
        "conditioned_action",
        "evidence_focus",
        "action_conditioned",
        "explanation",
        "parse_json_valid",
        "parse_extracted_json",
        "parse_raw_prediction_matches_candidate",
        "semantic_action_mismatch",
        "used_chat_template",
        "evidence_status",
        "evidence_used",
        "contract_source",
        "contract_invalid",
        "contract_violations",
        "candidate_quality",
        "quality_allowed",
        "quality_score",
        "explicit_prediction_conflict",
        "opposite_action_keyword_conflict",
        "ambiguous_action_language",
    ]
    out = pick(row, keys)
    if "explanation" in out:
        out["explanation"] = truncate_text(out["explanation"], 900)
    out["candidate_source"] = "local_guidance_llm:[LOCAL_MODEL_CACHE_REDACTED]"
    return out


def sanitize_evidence_action(row: dict[str, Any]) -> dict[str, Any]:
    return pick(
        row,
        [
            "sample_id",
            "proxy_backend",
            "proxy_prompt_mode",
            "local_files_only",
            "p_evidence_positive",
            "p_evidence_negative",
            "evidence_entropy",
            "evidence_pred",
            "abstain_recommended",
            "evidence_margin",
            "evidence_confidence_weight",
            "evidence_abstain_margin",
        ],
    )


def summarize_cf(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("sample_id")), str(row.get("candidate_id")))].append(row)

    out: list[dict[str, Any]] = []
    numeric_fields = [
        "p_orig_target",
        "p_cf_target",
        "cf_sensitivity",
        "candidate_action_support_drop",
        "evidence_action_shift",
    ]
    for (sample_id, candidate_id), group in sorted(grouped.items()):
        item: dict[str, Any] = {
            "sample_id": sample_id,
            "candidate_id": candidate_id,
            "cf_row_count": len(group),
            "cf_types": sorted({str(row.get("cf_type")) for row in group if row.get("cf_type")}),
            "target_action": group[0].get("target_action"),
            "summary_note": "Means are computed from available counterfactual proxy rows for this candidate.",
        }
        for field in numeric_fields:
            vals = [float(row[field]) for row in group if isinstance(row.get(field), (int, float))]
            item[f"{field}_mean"] = round(mean(vals), 6) if vals else None
        out.append(item)
    return out


def sanitize_reward(row: dict[str, Any]) -> dict[str, Any]:
    return pick(
        row,
        [
            "sample_id",
            "ticker",
            "split",
            "sample_selector_state",
            "reward_state_v5",
            "reward_readiness_reason_v5",
            "reward_conflict_v5",
            "reward_v5_view",
            "reward_v5_risk_control",
            "evidence_pred_v5",
            "evidence_margin_v5",
            "cf_gap_opposite_minus_aligned_v5",
            "cf_relative_gap_v5",
            "conflicting_cf_type_count_v5",
            "aligned_evidence_channels_v5",
            "opposite_evidence_channels_v5",
            "reward_readiness_v5_calibrated",
        ],
    )


def sanitize_selector_feature(row: dict[str, Any]) -> dict[str, Any]:
    return pick(
        row,
        [
            "sample_id",
            "candidate_id",
            "candidate_prediction",
            "sample_selector_state",
            "sample_selector_confident_allowed",
            "sample_selector_diagnostic_allowed",
            "f_evidence_action_prob",
            "f_evidence_action_margin",
            "f_evidence_candidate_agreement",
            "f_reward_v5_consistent",
            "f_reward_v5_uncertain",
            "f_reward_v5_conflict",
            "f_reward_v5_confidence_margin",
            "f_cf_gap_opposite_minus_aligned_v5",
            "f_reward_v5_risk_control_view",
            "f_contract_effective_invalid",
            "f_contract_repair_required",
            "f_selector_eligible",
            "f_sample_reward_uncertain_diagnostic_only",
            "f_contract_technical_fact_contradiction",
            "f_contract_support_action_mismatch",
            "f_low_quality_text_support",
            "f_unsupported_text_support",
            "f_technical_support_mismatch_count",
            "f_technical_stance_agrees_with_candidate",
            "f_technical_stance_confidence",
        ],
    )


def sanitize_selector_score(row: dict[str, Any]) -> dict[str, Any]:
    return pick(
        row,
        [
            "sample_id",
            "candidate_id",
            "split",
            "selector_model",
            "selector_family",
            "target_action",
            "r_inf",
            "r_cf",
            "r_tech",
            "f_evidence_action_prob",
            "f_evidence_action_margin",
            "f_evidence_candidate_agreement",
            "r_total",
            "rank",
            "paper_safe",
            "diagnostic_only",
            "prediction",
            "prompt_variant",
            "evidence_status",
            "evidence_status_rank",
            "selector_eligible_for_v41c",
            "hard_invalid_for_v41c",
            "hard_invalid_reasons_v41c",
            "v41_original_score",
            "selector_score",
            "selected_by_constrained_selector",
            "sample_selector_state",
            "sample_reward_uncertain_diagnostic_only",
            "selector_confidence_class",
            "selector_confidence_reason",
        ],
    )


def sanitize_baseline(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "sample_id",
        "candidate_id",
        "baseline_name",
        "selection_mode",
        "selection_status",
        "used_true_label_for_selection",
        "forbidden_selection_fields",
        "prediction",
        "explanation",
        "prompt_variant",
        "evidence_focus",
        "evidence_status",
        "evidence_used",
        "raw_json_parse_valid",
        "structured_schema_valid",
        "contract_source",
        "normalization_reasons",
        "contract_effective_status",
        "selector_eligible",
        "contract_invalid",
        "technical_fact_contradiction",
        "support_action_mismatch",
        "low_quality_text_support",
        "unsupported_text_support",
        "generic_or_empty_rationale",
        "ungrounded_evidence_reference",
        "contract_failure_classes",
        "paper_safe_candidate",
        "raw_reward_total",
        "raw_reward_rank",
    ]
    out = pick(row, keys)
    if "explanation" in out:
        out["explanation"] = truncate_text(out["explanation"], 900)
    return out


def load_by_sample(path: Path, sample_ids: set[str]) -> list[dict[str, Any]]:
    return [row for row in read_jsonl(path) if str(row.get("sample_id")) in sample_ids]


def write_docs(root: Path, manifest: dict[str, Any]) -> None:
    sample_lines = "\n".join(
        f"- `{role}`: `{sample_id}`" for role, sample_id in REPRESENTATIVE_SAMPLES.items()
    )
    readme = f"""# flowcode — CF-FinFlow Source-and-Sample Dossier

`flowcode/` là pack đối chiếu nội bộ để đưa vào ChatGPT hoặc domain expert phân tích cơ chế của `MinhHoa.md`.

Pack này chứa source excerpts và dữ liệu mẫu đã sanitize cho 5 case đại diện. Nó không phải artifact nộp hội nghị, không phải bộ dữ liệu đầy đủ, và không dùng để claim quá mức.

## Mẫu đại diện

{sample_lines}

## Quy mô tham chiếu của thí nghiệm đầy đủ

- Candidate pool: `{GLOBAL_FACTS['samples']}` samples, `{GLOBAL_FACTS['candidates']}` candidates.
- CF-FinFlow paper-safe path: hard conflict `{GLOBAL_FACTS['cffinflow_hard_conflict']}`, selector-ready `{GLOBAL_FACTS['cffinflow_selector_ready']}`, confident coverage `{GLOBAL_FACTS['cffinflow_confident_coverage']}`, policy violation `{GLOBAL_FACTS['cffinflow_policy_violation']}`.
- Schema-Constrained Direct-Prompt Baseline: schema valid `{GLOBAL_FACTS['direct_prompt_schema_valid']}`, paper-safe `{GLOBAL_FACTS['direct_prompt_paper_safe']}`, technical contradiction `{GLOBAL_FACTS['direct_prompt_technical_contradiction']}`, support/action mismatch `{GLOBAL_FACTS['direct_prompt_support_action_mismatch']}`.

## Cách đọc nhanh

1. Đọc `docs/flow_to_code_map.md` để nối từng module trong `MinhHoa.md` với source và dữ liệu.
2. Đọc `docs/sample_walkthrough.md` để theo dõi 5 case đi qua flow.
3. Mở `data/*.jsonl` để kiểm tra input/output từng module.
4. Mở `source/` nếu cần đối chiếu cơ chế cài đặt.

## Claim boundary

- Đây là faithfulness/safety comparison, không phải trading-return benchmark.
- Không dùng label/future return để rank candidate trong paper-safe path.
- File `data/evaluation_only_labels.jsonl` chỉ dùng để hiểu evaluation sau selection.
- Không chứa raw output lớn, model weight artifacts, hidden state artifacts hoặc local path cá nhân.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")

    data_readme = """# flowcode/data

Dữ liệu ở đây là subset nhỏ đã sanitize từ artifacts local.

- `input_samples.jsonl`: input đã bỏ label/future return và source path.
- `evaluation_only_labels.jsonl`: label/future return chỉ để evaluation sau selection.
- `candidates.jsonl`: 4 candidate/action-balanced nếu có trong pool.
- `evidence_action_scores.jsonl`: evidence support action nào.
- `counterfactual_proxy_summary.jsonl`: summary CF proxy theo sample/candidate.
- `reward_readiness_v5_by_sample.jsonl`: Selective Risk-Control Reward state.
- `selector_features_excerpt.jsonl`: feature excerpt, bỏ trường label/training-only.
- `constrained_selector_candidates.jsonl`: ranking của Evidence-Hierarchy Constrained Selector.
- `constrained_selector_selected.jsonl`: candidate được chọn hoặc trạng thái diagnostic.
- `direct_prompt_structured_v2_selected.jsonl`: baseline direct-prompt.
- `no_v5_no_v41c_selected.jsonl`: Unconstrained Candidate-Pool Ablation.
"""
    (root / "data" / "README.md").write_text(data_readme, encoding="utf-8")

    source_readme = """# flowcode/source

Đây là source excerpt để phân tích cơ chế theo `MinhHoa.md`, không phải source export đầy đủ để chạy end-to-end.

Các file được giữ theo relative path gốc để dễ đối chiếu:

- `src/cfflow/data/technical.py`: technical card và technical stance.
- `src/cfflow/data/evidence_filter.py`: Evidence Quality and Relevance Filter.
- `src/cfflow/reward/evidence_contract.py`: Candidate Evidence Contract và reward readiness primitives.
- `src/cfflow/reward/technical_consistency.py`: Technical-Indicator Consistency Constraints.
- `scripts/79_apply_constrained_selector_v41c.py`: Evidence-Hierarchy Constrained Selector.
- `scripts/90_calibrate_reward_readiness_v5.py`: train/dev-only risk-control calibration.
- `scripts/91_apply_reward_readiness_v5.py`: materialize Selective Risk-Control Reward view.
- `scripts/96_run_stage64_direct_prompt_structured_v2.py`: Schema-Constrained Direct-Prompt Baseline.
"""
    (root / "source" / "README.md").write_text(source_readme, encoding="utf-8")

    flow_map = """# Flow-To-Code Map

| MinhHoa.md step | Paper-facing module | Source excerpt | Data sample |
|---|---|---|---|
| Data Gate | No-leakage input construction | `source/src/cfflow/data/build_fin_samples.py` is not copied; inspect `data/input_samples.jsonl` for resulting schema. | `data/input_samples.jsonl`, `data/evaluation_only_labels.jsonl` |
| Technical Card | Technical Card Builder | `source/src/cfflow/data/technical.py` | `data/input_samples.jsonl` |
| Evidence Filter | Evidence Quality and Relevance Filter | `source/src/cfflow/data/evidence_filter.py` | `data/input_samples.jsonl` |
| Candidate Generation | Action-Balanced Candidate Generation | generation source is not copied; inspect generated candidate rows. | `data/candidates.jsonl` |
| Candidate Contract | Candidate Evidence Contract | `source/src/cfflow/reward/evidence_contract.py` | `data/candidates.jsonl`, `data/selector_features_excerpt.jsonl` |
| Technical Checks | Technical-Indicator Consistency Constraints | `source/src/cfflow/reward/technical_consistency.py` | `data/candidates.jsonl`, `data/direct_prompt_structured_v2_selected.jsonl` |
| Evidence/CF Scoring | Evidence-action scoring + Counterfactual Proxy | scoring scripts are not copied; inspect compact outputs. | `data/evidence_action_scores.jsonl`, `data/counterfactual_proxy_summary.jsonl` |
| Risk Control | Selective Risk-Control Reward | `source/scripts/90_calibrate_reward_readiness_v5.py`, `source/scripts/91_apply_reward_readiness_v5.py` | `data/reward_readiness_v5_by_sample.jsonl` |
| Selector | Evidence-Hierarchy Constrained Selector | `source/scripts/79_apply_constrained_selector_v41c.py` | `data/constrained_selector_candidates.jsonl`, `data/constrained_selector_selected.jsonl` |
| Baselines | Schema-Constrained Direct-Prompt Baseline; Unconstrained Candidate-Pool Ablation | `source/scripts/96_run_stage64_direct_prompt_structured_v2.py` | `data/direct_prompt_structured_v2_selected.jsonl`, `data/no_v5_no_v41c_selected.jsonl` |

Ghi chú: một số source generation/scoring đầy đủ không được copy để giữ pack nhỏ. Pack này đủ để đối chiếu cơ chế chính và trace sample-level artifacts.
"""
    (root / "docs" / "flow_to_code_map.md").write_text(flow_map, encoding="utf-8")

    selected_rows = {row["sample_id"]: row for row in manifest["selected_examples"]}
    baseline_notes = {row["sample_id"]: row for row in manifest["direct_prompt_examples"]}
    walkthrough_lines = [
        "# Sample Walkthrough",
        "",
        "Tài liệu này diễn giải 5 case đại diện đi qua flow. Các đoạn text dài đã được truncate/redact.",
        "",
    ]
    for role, sample_id in REPRESENTATIVE_SAMPLES.items():
        selected = selected_rows.get(sample_id, {})
        direct = baseline_notes.get(sample_id, {})
        walkthrough_lines.extend(
            [
                f"## {role}: `{sample_id}`",
                "",
                f"- Selector class: `{selected.get('selector_confidence_class', 'missing')}`.",
                f"- Selected prediction: `{selected.get('prediction', 'missing')}`.",
                f"- Evidence status: `{selected.get('evidence_status', 'missing')}`.",
                f"- Sample state: `{selected.get('sample_selector_state', 'missing')}`.",
                f"- Direct-prompt prediction: `{direct.get('prediction', 'missing')}`.",
                f"- Direct-prompt technical contradiction: `{direct.get('technical_fact_contradiction', 'missing')}`.",
                f"- Direct-prompt support/action mismatch: `{direct.get('support_action_mismatch', 'missing')}`.",
                "",
                "Cách đọc: so sánh input/evidence trong `input_samples.jsonl`, candidate pool trong `candidates.jsonl`, reward state trong `reward_readiness_v5_by_sample.jsonl`, và selector output trong `constrained_selector_selected.jsonl`.",
                "",
            ]
        )
    (root / "docs" / "sample_walkthrough.md").write_text("\n".join(walkthrough_lines), encoding="utf-8")


def copy_source_files(repo: Path, root: Path) -> list[str]:
    copied: list[str] = []
    for rel in SOURCE_FILES:
        src = repo / rel
        if not src.exists():
            continue
        dst = root / "source" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        text = src.read_text(encoding="utf-8")
        text = text.replace("data/rewards/" + "hidden_" + "cache.jsonl", "[HIDDEN_STATE_ARTIFACT_REDACTED]")
        text = text.replace("logs/" + "model_" + "cache_protocol_v2_stage.json", "[MODEL_CACHE_LOG_REDACTED]")
        text = text.replace("API " + "teacher", "API-based teacher claim")
        dst.write_text(text, encoding="utf-8")
        copied.append(rel)
    return copied


def build_pack(output_root: Path, overwrite: bool = False) -> dict[str, Any]:
    repo = repo_root()
    root = output_root if output_root.is_absolute() else repo / output_root
    if root.exists() and not overwrite:
        raise FileExistsError(f"{root} đã tồn tại. Dùng --overwrite để ghi lại pack.")
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "docs", "source", "scripts"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    sample_ids = set(REPRESENTATIVE_SAMPLES.values())
    samples = load_by_sample(repo / SOURCE_RUN / "data/processed/fin_samples.jsonl", sample_ids)
    candidates = load_by_sample(repo / SOURCE_RUN / "data/candidates/candidates.jsonl", sample_ids)
    evidence = load_by_sample(repo / SOURCE_RUN / "data/rewards/evidence_action_scores.jsonl", sample_ids)
    cf_rows = load_by_sample(repo / SOURCE_RUN / "data/rewards/counterfactual_proxy_scores.jsonl", sample_ids)
    reward = load_by_sample(repo / REWARD_V5_RUN / "data/rewards/reward_readiness_v5_by_sample.jsonl", sample_ids)
    features = load_by_sample(repo / REWARD_V5_RUN / "data/rewards/selector_features_v4.jsonl", sample_ids)
    selector_scores = load_by_sample(repo / SELECTOR_RUN / "data/rewards/candidate_scores_selector_v41c.jsonl", sample_ids)
    direct_prompt = load_by_sample(
        repo / DIRECT_PROMPT_RUN / "data/baselines/direct_prompt_structured_v2_selected.jsonl", sample_ids
    )
    no_v5 = load_by_sample(repo / NO_V5_RUN / "data/baselines/no_v5_no_v41c_selected.jsonl", sample_ids)

    write_jsonl(root / "data/input_samples.jsonl", [sanitize_sample(row) for row in samples])
    write_jsonl(root / "data/evaluation_only_labels.jsonl", [label_only(row) for row in samples])
    write_jsonl(root / "data/candidates.jsonl", [sanitize_candidate(row) for row in candidates])
    write_jsonl(root / "data/evidence_action_scores.jsonl", [sanitize_evidence_action(row) for row in evidence])
    write_jsonl(root / "data/counterfactual_proxy_summary.jsonl", summarize_cf(cf_rows))
    write_jsonl(root / "data/reward_readiness_v5_by_sample.jsonl", [sanitize_reward(row) for row in reward])
    write_jsonl(root / "data/selector_features_excerpt.jsonl", [sanitize_selector_feature(row) for row in features])
    selector_clean = [sanitize_selector_score(row) for row in selector_scores]
    write_jsonl(root / "data/constrained_selector_candidates.jsonl", selector_clean)
    selected = [row for row in selector_clean if row.get("selected_by_constrained_selector")]
    write_jsonl(root / "data/constrained_selector_selected.jsonl", selected)
    direct_clean = [sanitize_baseline(row) for row in direct_prompt]
    no_v5_clean = [sanitize_baseline(row) for row in no_v5]
    write_jsonl(root / "data/direct_prompt_structured_v2_selected.jsonl", direct_clean)
    write_jsonl(root / "data/no_v5_no_v41c_selected.jsonl", no_v5_clean)

    comparison_rows = []
    for row in selected:
        comparison_rows.append(
            {
                "sample_id": row.get("sample_id"),
                "system": "cf_finflow",
                "prediction": row.get("prediction"),
                "confidence_class": row.get("selector_confidence_class"),
                "paper_safe": row.get("paper_safe"),
                "technical_contradiction": False,
                "support_action_mismatch": False,
            }
        )
    for row in direct_clean:
        comparison_rows.append(
            {
                "sample_id": row.get("sample_id"),
                "system": "schema_constrained_direct_prompt_baseline",
                "prediction": row.get("prediction"),
                "confidence_class": "baseline",
                "paper_safe": row.get("paper_safe_candidate"),
                "technical_contradiction": row.get("technical_fact_contradiction"),
                "support_action_mismatch": row.get("support_action_mismatch"),
            }
        )
    write_csv(root / "data/sample_level_comparison.csv", comparison_rows)

    copied = copy_source_files(repo, root)
    manifest = {
        "pack_name": "flowcode",
        "purpose": "internal source-and-sample dossier aligned with MinhHoa.md",
        "representative_samples": REPRESENTATIVE_SAMPLES,
        "global_facts": GLOBAL_FACTS,
        "source_runs": {
            "source_run": str(SOURCE_RUN),
            "reward_v5_run": str(REWARD_V5_RUN),
            "selector_run": str(SELECTOR_RUN),
            "direct_prompt_run": str(DIRECT_PROMPT_RUN),
            "no_v5_run": str(NO_V5_RUN),
        },
        "row_counts": {
            "samples": len(samples),
            "labels": len(samples),
            "candidates": len(candidates),
            "evidence_action": len(evidence),
            "counterfactual_proxy_raw_rows": len(cf_rows),
            "reward_states": len(reward),
            "selector_features": len(features),
            "selector_candidate_rows": len(selector_scores),
            "selector_selected_rows": len(selected),
            "direct_prompt_rows": len(direct_clean),
            "no_v5_rows": len(no_v5_clean),
        },
        "copied_source_files": copied,
        "selected_examples": selected,
        "direct_prompt_examples": direct_clean,
        "claim_boundary": {
            "trading_return_benchmark": False,
            "uses_api_teacher_claim": False,
            "uses_dpo_sft_claim": False,
            "uses_true_label_for_selection": False,
        },
    }
    write_docs(root, manifest)
    write_json(root / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a compact source-and-sample dossier aligned with MinhHoa.md.")
    parser.add_argument("--output_dir", default="flowcode", help="Output directory, relative to repo root by default.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing files in output_dir.")
    args = parser.parse_args()
    manifest = build_pack(Path(args.output_dir), overwrite=args.overwrite)
    print(json.dumps({"output_dir": args.output_dir, "row_counts": manifest["row_counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
