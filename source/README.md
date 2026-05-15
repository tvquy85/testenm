# flowcode/source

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
