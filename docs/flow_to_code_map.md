# Flow-To-Code Map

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
