# flowcode/data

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
