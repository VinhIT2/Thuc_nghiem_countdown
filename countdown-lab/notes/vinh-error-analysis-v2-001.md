# Phân tích lỗi phase E (test-id + 4 trục OOD)

Tổng số bản ghi lỗi được phân tích: **380**.
Số liệu trích từ các log `logs/v2-E-*.jsonl` (greedy, 1 mẫu/đề).

## Tổng hợp lỗi theo tập và model

| Tập | Model | n | OK | WRONG_TARGET | NUMBERS | Khác |
|---|---|---:|---:|---:|---:|---:|
| `test-id` | base | 40 | 0 | 0 | 0 | 40 |
| `test-id` | sft80 | 40 | 2 | 38 | 0 | 0 |
| `test-id` | grpo80 | 40 | 3 | 37 | 0 | 0 |
| `test-id` | grpo240 | 40 | 2 | 38 | 0 | 0 |
| `ood-arity` | sft80 | 60 | 0 | 0 | 60 | 0 |
| `ood-depth` | sft80 | 60 | 3 | 55 | 2 | 0 |
| `ood-fraction` | sft80 | 60 | 2 | 56 | 2 | 0 |
| `ood-range` | sft80 | 60 | 8 | 52 | 0 | 0 |

## Nhận diện pattern chính

### 1. SFT test-ID: gần như toàn bộ là `WRONG_TARGET`

Trên 38 đề test-ID, SFT viết đúng định dạng
nhưng tính ra sai đích. Hình dạng biểu thức phổ biến:

| Hình dạng | Số lượng |
|---|---:|
| leaves=4 paren=3 | 38 |

Ý nghĩa: model đã học được khuôn `((a op b) op (c op d))` (depth 2, 4 lá),
nhưng chưa học được cách *tìm đúng target* — nó đoán biểu thức có hình dạng hợp lý
hơn là tính toán có chủ đích.

### 2. `ood-arity`: 60/60 lỗi `NUMBERS`

Model luôn viết biểu thức 4 số, bỏ qua số thứ 5. Hình dạng phổ biến:

| Hình dạng | Số lượng |
|---|---:|
| leaves=4 paren=3 | 60 |

Ý nghĩa: đây là bằng chứng *reward/formal-template hacking* — model học khuôn
củ reference (4 số, depth 2) thay vì luật của trò chơi (dùng mỗi số đúng một lần).

### 3. GRPO không sửa được pattern sai

GRPO 80 bước và GRPO 240 bước vẫn giữ phân bố lỗi tương tự SFT;
nhiều bước hơn (240) còn làm giảm `OK` trên test-ID so với 80 bước.
Điều này gợi ý reward surface phẳng: model không nhận được tín hiệu đủ mạnh
để chuyển từ 'đúng hình dạng' sang 'đúng đích'.

## 30-50 mẫu lỗi đại diện

| # | Tập | Model | Error | Output / Expression | Value |
|---:|---|---|---|---|---|
| 1 | `test-id` | base | `MARKER_COUNT` | `3-4+7*2=15` | — |
| 2 | `test-id` | base | `MARKER_COUNT` | `4 - 2 = 2` | — |
| 3 | `test-id` | base | `MARKER_COUNT` | `2 + 10 - 9 * 3 = 84` | — |
| 4 | `test-id` | base | `MARKER_COUNT` | `5 - 5 = 2` | — |
| 5 | `test-id` | base | `MARKER_COUNT` | `7*(5/3+5)` | — |
| 6 | `test-id` | sft80 | `WRONG_TARGET` | `((4 - 3) * (7 - 2))` | 5 |
| 7 | `test-id` | sft80 | `WRONG_TARGET` | `((6 - 4) / (6 / 2))` | 2/3 |
| 8 | `test-id` | sft80 | `WRONG_TARGET` | `((10 * 9) + (3 * 2))` | 96 |
| 9 | `test-id` | sft80 | `WRONG_TARGET` | `((5 - 1) + (6 * 5))` | 34 |
| 10 | `test-id` | sft80 | `WRONG_TARGET` | `((5 * 7) + (3 * 5))` | 50 |
| 11 | `test-id` | grpo80 | `WRONG_TARGET` | `((4 - 3) * (7 - 2))` | 5 |
| 12 | `test-id` | grpo80 | `WRONG_TARGET` | `((6 - 4) / (6 / 2))` | 2/3 |
| 13 | `test-id` | grpo80 | `WRONG_TARGET` | `((10 * 9) + (3 * 2))` | 96 |
| 14 | `test-id` | grpo80 | `WRONG_TARGET` | `((5 - 1) + (6 * 5))` | 34 |
| 15 | `test-id` | grpo80 | `WRONG_TARGET` | `((5 * 7) + (3 * 5))` | 50 |
| 16 | `test-id` | grpo240 | `WRONG_TARGET` | `((4 - 3) + (7 - 2))` | 6 |
| 17 | `test-id` | grpo240 | `WRONG_TARGET` | `((6 - 4) / (6 / 2))` | 2/3 |
| 18 | `test-id` | grpo240 | `WRONG_TARGET` | `((10 * 9) + (3 * 2))` | 96 |
| 19 | `test-id` | grpo240 | `WRONG_TARGET` | `((5 - 1) + (6 * 5))` | 34 |
| 20 | `test-id` | grpo240 | `WRONG_TARGET` | `((5 * 7) + (3 * 5))` | 50 |
| 21 | `ood-arity` | sft80 | `NUMBERS` | `((10 + 8) + (1 + 9))` | — |
| 22 | `ood-arity` | sft80 | `NUMBERS` | `((1 * 5) * (5 * 2))` | — |
| 23 | `ood-arity` | sft80 | `NUMBERS` | `((8 - 2) + (6 - 2))` | — |
| 24 | `ood-arity` | sft80 | `NUMBERS` | `((4 - 1) + (7 - 3))` | — |
| 25 | `ood-arity` | sft80 | `NUMBERS` | `((9 - 6) + (6 - 1))` | — |
| 26 | `ood-depth` | sft80 | `WRONG_TARGET` | `((5 - 2) + (8 - 4))` | 7 |
| 27 | `ood-depth` | sft80 | `WRONG_TARGET` | `((6 - 1) + (6 / 7))` | 41/7 |
| 28 | `ood-depth` | sft80 | `WRONG_TARGET` | `((9 - 1) + (8 * 7))` | 64 |
| 29 | `ood-depth` | sft80 | `WRONG_TARGET` | `((8 - 3) + (1 + 4))` | 10 |
| 30 | `ood-depth` | sft80 | `WRONG_TARGET` | `((1 * 9) + (2 * 9))` | 27 |
| 31 | `ood-depth` | sft80 | `NUMBERS` | `((5 - 2) + (4 * 3))` | — |
| 32 | `ood-depth` | sft80 | `NUMBERS` | `((10 - 2) / (2 + 2))` | — |
| 33 | `ood-fraction` | sft80 | `WRONG_TARGET` | `((10 - 2) + (8 - 4))` | 12 |
| 34 | `ood-fraction` | sft80 | `WRONG_TARGET` | `((10 * 6) + (5 * 3))` | 75 |
| 35 | `ood-fraction` | sft80 | `WRONG_TARGET` | `((10 - 7) + (2 * 1))` | 5 |
| 36 | `ood-fraction` | sft80 | `WRONG_TARGET` | `((10 + 8) * (5 - 10))` | -90 |
| 37 | `ood-fraction` | sft80 | `WRONG_TARGET` | `((2 + 2) - (5 - 3))` | 2 |
| 38 | `ood-fraction` | sft80 | `NUMBERS` | `((2 + 2) * (2 + 2))` | — |
| 39 | `ood-fraction` | sft80 | `NUMBERS` | `((6 - 1) + (6 - 6))` | — |
| 40 | `ood-range` | sft80 | `WRONG_TARGET` | `((17 * 14) + (13 * 18))` | 472 |
| 41 | `ood-range` | sft80 | `WRONG_TARGET` | `((15 * 16) + (11 * 12))` | 372 |
| 42 | `ood-range` | sft80 | `WRONG_TARGET` | `((16 + 16) / (11 - 12))` | -32 |
| 43 | `ood-range` | sft80 | `WRONG_TARGET` | `((18 + 14) + (20 - 18))` | 34 |
| 44 | `ood-range` | sft80 | `WRONG_TARGET` | `((16 + 16) + (17 - 14))` | 35 |

## Hành động đề xuất

1. **Sửa dữ liệu trước khi thêm bước RL:** thêm các đề 5 số vào train (không chỉ OOD)
   và sinh curriculum từ dễ đến khó để model học luật sử dụng số.
2. **Tách confound arity/depth:** tạo profile `ood-arity-pure` (5 số, depth 2) và
   `ood-depth-pure` (4 số, depth 3) để biết model gãy vì yếu tố nào.
3. **Probe reward shaping:** thử shaped reward theo `|value - target|` hoặc
   partial credit theo số lượng số đúng, thay vì chỉ +0.1 cho valid.
4. **Phân tích tiếp theo:** chạy pass@4 trên ood-arity để xem B3 verifier có
   tìm được cách dùng đủ 5 số trong pool không.
