# Sample Walkthrough

Tài liệu này diễn giải 5 case đại diện đi qua flow. Các đoạn text dài đã được truncate/redact.

## confident: `AAPL_2020-02-19`

- Selector class: `confident`.
- Selected prediction: `Negative`.
- Evidence status: `supported`.
- Sample state: `selector_ready`.
- Direct-prompt prediction: `Unknown`.
- Direct-prompt technical contradiction: `False`.
- Direct-prompt support/action mismatch: `False`.

Cách đọc: so sánh input/evidence trong `input_samples.jsonl`, candidate pool trong `candidates.jsonl`, reward state trong `reward_readiness_v5_by_sample.jsonl`, và selector output trong `constrained_selector_selected.jsonl`.

## diagnostic_only: `AAPL_2020-08-20`

- Selector class: `diagnostic_only`.
- Selected prediction: `Positive`.
- Evidence status: `supported`.
- Sample state: `reward_uncertain_diagnostic_only`.
- Direct-prompt prediction: `Positive`.
- Direct-prompt technical contradiction: `False`.
- Direct-prompt support/action mismatch: `False`.

Cách đọc: so sánh input/evidence trong `input_samples.jsonl`, candidate pool trong `candidates.jsonl`, reward state trong `reward_readiness_v5_by_sample.jsonl`, và selector output trong `constrained_selector_selected.jsonl`.

## low_confidence: `PEP_2021-05-24`

- Selector class: `low_confidence`.
- Selected prediction: `Positive`.
- Evidence status: `limited`.
- Sample state: `selector_ready`.
- Direct-prompt prediction: `Unknown`.
- Direct-prompt technical contradiction: `True`.
- Direct-prompt support/action mismatch: `False`.

Cách đọc: so sánh input/evidence trong `input_samples.jsonl`, candidate pool trong `candidates.jsonl`, reward state trong `reward_readiness_v5_by_sample.jsonl`, và selector output trong `constrained_selector_selected.jsonl`.

## direct_prompt_technical_contradiction: `ABBV_2020-02-19`

- Selector class: `diagnostic_only`.
- Selected prediction: `Positive`.
- Evidence status: `supported`.
- Sample state: `reward_uncertain_diagnostic_only`.
- Direct-prompt prediction: `Unknown`.
- Direct-prompt technical contradiction: `True`.
- Direct-prompt support/action mismatch: `False`.

Cách đọc: so sánh input/evidence trong `input_samples.jsonl`, candidate pool trong `candidates.jsonl`, reward state trong `reward_readiness_v5_by_sample.jsonl`, và selector output trong `constrained_selector_selected.jsonl`.

## direct_prompt_support_action_mismatch: `WMT_2020-02-19`

- Selector class: `confident`.
- Selected prediction: `Negative`.
- Evidence status: `supported`.
- Sample state: `selector_ready`.
- Direct-prompt prediction: `Unknown`.
- Direct-prompt technical contradiction: `False`.
- Direct-prompt support/action mismatch: `True`.

Cách đọc: so sánh input/evidence trong `input_samples.jsonl`, candidate pool trong `candidates.jsonl`, reward state trong `reward_readiness_v5_by_sample.jsonl`, và selector output trong `constrained_selector_selected.jsonl`.
