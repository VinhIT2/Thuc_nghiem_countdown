# Tờ rút gọn buổi hướng dẫn — 2026-11-29

## 1. Nói trong 60 giây

Dự án xây dựng pipeline RLVR hoàn chỉnh cho Countdown: dữ liệu đóng băng, parser/verifier chính xác bằng `Fraction`, baseline B0–B3, SFT LoRA (B4), GRPO binary/shaped (B5), đánh giá ID/OOD và phân tích lỗi. Kết quả quan trọng không phải “RL tăng điểm”: SFT học đúng định dạng nhưng độ chính xác thấp; GRPO chưa vượt SFT; shaped reward tạo partial credit nhưng không tăng tỉ lệ giải đúng; mô hình gãy rõ trên đề 5 số vì bỏ một số. Đây là kết quả âm có kiểm soát, phù hợp để luận giải về hạn chế của RLVR ở quy mô nhỏ.

## 2. Bảng số liệu để trình bày

### Validation 40 đề (`data-v2/validation.jsonl`, greedy 1 mẫu)

| Cấu hình | valid | pass@1 | CI 95% |
|---|---:|---:|---|
| B0 direct | 0.000 | 0.000 | [0, 0] |
| B1 few-shot | 0.425 | 0.025 | [0, 0.075] |
| B2 vote N=4 | 0.900 | — | — |
| B3 verifier N=4 | ~0.90 | — | pass@4 = 0.000 |
| B4 SFT ckpt-80 | 0.975 | 0.175 | [0.075, 0.300] |
| B5 GRPO binary ckpt-80 | 0.975 | 0.175 | [0.075, 0.300] |
| B5 shaped ckpt-80 | 0.975 | 0.175 | [0.075, 0.300] |
| GRPO binary 240 bước | 0.975 | 0.100 | [0.025, 0.200] |

### Test-ID và OOD (B4 SFT ckpt-80)

| Tập | n | valid | pass@1 |
|---|---:|---:|---:|
| test-id | 40 | 1.000 | 0.050 |
| ood-range | 60 | 1.000 | 0.133 |
| ood-arity | 60 | 0.000 | 0.000 |
| ood-fraction | 60 | 0.967 | 0.033 |
| ood-depth | 60 | 0.967 | 0.050 |

## 3. Ba kết luận có bằng chứng

1. **Format là điều kiện cần:** B0 sai 40/40 ở marker; B2/B3 không thể cứu vì không parse được output.
2. **Steps không thay thế được dữ liệu/objective:** control 96 đề cho thấy số bước mua định dạng; GRPO 240 bước làm pass@1 giảm từ 0.175 xuống 0.100.
3. **OOD gap cục bộ hóa ở số lượng số:** 60/60 đề 5 số bị `NUMBERS`; mô hình viết đúng 4 hằng số theo khuôn depth-2. Tuy nhiên `ood-arity` confound arity với depth, chưa được tách sạch.

## 4. Sản phẩm đã có

- Repository đồng bộ; dữ liệu `data/`, `data-v2/` đóng băng kèm SHA-256.
- 68 test CPU xanh, gồm 23 test đối kháng cho verifier/reward/select.
- 3 adapter tối giản trong `adapters/` (~2.2 MB/adapter), tái lập được không cần train.
- Log thô, manifest, runtime, 8 experiment card và bảng kết quả ID/OOD.
- Phân tích 380 bản ghi lỗi, trích 44 mẫu đại diện: `notes/vinh-error-analysis-v2-001.md`.
- PDF giải thích module: `docs/kien-truc-module.pdf` (19 trang).

## 5. Demo nhanh

```bash
python -m pytest -q
python scripts/error_analysis.py
python -m src.baseline --dataset data-v2/validation.jsonl --out logs/demo-b4.jsonl \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --n 1 --style direct \
  --adapter adapters/sft-v2-ckpt80 --config-id demo-b4
```

## 6. Câu hỏi cần thầy/cô chốt

1. Kết quả GRPO không cải thiện có được chấp nhận như một kết quả nghiên cứu hợp lệ cho Gói C không?
2. Nên giữ phạm vi hiện tại (mô hình 0.5B, 1 seed) hay ưu tiên thêm seed/đề để tăng độ chắc chắn?
3. Có nên tách `ood-arity` thành profile thuần 5 số/depth-2 trước khi kết luận về arity?
4. Hình thức báo cáo cuối kỳ: báo cáo khoa học ngắn, slide demo, hoặc notebook tái lập?
5. Tiêu chí đánh giá ưu tiên: tính đúng đắn của verifier, chất lượng thí nghiệm âm, hay mức cải thiện pass@1?

## 7. Giới hạn phải nói thật

- Một seed cho mỗi cấu hình train; validation 40 đề cho CI rộng.
- GPU 4 GB, chưa có điều kiện hội tụ hoặc replicate đa seed.
- `ood-arity` đổi đồng thời 5 số và depth 3.
- Adapter/checkpoint đã ship tối giản, nhưng demo trên máy đồng nghiệp vẫn cần quyền Collaborators và môi trường Python.
