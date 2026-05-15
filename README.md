# flowcode — CF-FinFlow Source-and-Sample Dossier

`flowcode/` là pack đối chiếu nội bộ để đưa vào ChatGPT hoặc domain expert phân tích cơ chế của `MinhHoa.md`.

Pack này chứa source excerpts và dữ liệu mẫu đã sanitize cho 5 case đại diện. Nó không phải artifact nộp hội nghị, không phải bộ dữ liệu đầy đủ, và không dùng để claim quá mức.

## Mẫu đại diện

- `confident`: `AAPL_2020-02-19`
- `diagnostic_only`: `AAPL_2020-08-20`
- `low_confidence`: `PEP_2021-05-24`
- `direct_prompt_technical_contradiction`: `ABBV_2020-02-19`
- `direct_prompt_support_action_mismatch`: `WMT_2020-02-19`

## Quy mô tham chiếu của thí nghiệm đầy đủ

- Candidate pool: `512` samples, `2048` candidates.
- CF-FinFlow paper-safe path: hard conflict `0/512`, selector-ready `457/512`, confident coverage `454/512`, policy violation `0`.
- Schema-Constrained Direct-Prompt Baseline: schema valid `512/512`, paper-safe `206/512`, technical contradiction `141/512`, support/action mismatch `31/512`.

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
