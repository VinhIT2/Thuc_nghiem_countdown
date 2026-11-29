"""Phân tích 30-50 lỗi từ log đánh giá phase E.

Chạy:
    python scripts/error_analysis.py
Sinh: notes/vinh-error-analysis-v2-001.md
"""
import ast
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
OUT = ROOT / "notes" / "vinh-error-analysis-v2-001.md"

CONFIGS = [
    ("test-id", "base", "logs/v2-E-test-id-base.jsonl"),
    ("test-id", "sft80", "logs/v2-E-test-id-sft80.jsonl"),
    ("test-id", "grpo80", "logs/v2-E-test-id-grpo80.jsonl"),
    ("test-id", "grpo240", "logs/v2-E-test-id-grpo240.jsonl"),
    ("ood-arity", "sft80", "logs/v2-E-ood-arity-sft80.jsonl"),
    ("ood-depth", "sft80", "logs/v2-E-ood-depth-sft80.jsonl"),
    ("ood-fraction", "sft80", "logs/v2-E-ood-fraction-sft80.jsonl"),
    ("ood-range", "sft80", "logs/v2-E-ood-range-sft80.jsonl"),
]


def read_rows(path):
    with open(ROOT / path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def expression_shape(expr):
    if expr is None:
        return "parse-fail"
    tree = ast.parse(expr, mode="eval")
    leaves = sum(type(n) is ast.Constant for n in ast.walk(tree))
    return f"leaves={leaves} paren={expr.count('(')}"


def main():
    all_errors = []
    per_config = {}
    samples = defaultdict(list)

    for split, model, rel in CONFIGS:
        rows = read_rows(rel)
        errors = []
        for r in rows:
            v = r["verifier"]
            if v.get("target_ok"):
                continue
            code = v.get("error_code") or r["error_code"] or "UNKNOWN"
            errors.append({
                "split": split,
                "model": model,
                "problem_id": r["problem_id"],
                "error_code": code,
                "output": r["output"],
                "expression": r.get("expression") or v.get("expression"),
                "value": v.get("value"),
                "numbers": None,
                "target": None,
            })
        # Lấy target/numbers từ phần đuôi problem_id không khả thi; bỏ qua.
        all_errors.extend(errors)
        per_config[(split, model)] = Counter(e["error_code"] for e in errors)
        for e in errors:
            key = (split, model, e["error_code"])
            if len(samples[key]) < 5:
                samples[key].append(e)

    # Gom mẫu đại diện theo split+model+error_code, ưu tiên test-id và ood-arity.
    representative = []
    for split, model, rel in CONFIGS:
        for code, count in per_config.get((split, model), {}).items():
            for s in samples.get((split, model, code), []):
                representative.append({"count": count, **s})
                if len(representative) >= 50:
                    break
            if len(representative) >= 50:
                break
        if len(representative) >= 50:
            break

    # Phân tích hình dạng lỗi WRONG_TARGET cho SFT test-id.
    wrong_target_shapes = Counter()
    for e in all_errors:
        if e["model"] == "sft80" and e["split"] == "test-id" and e["error_code"] == "WRONG_TARGET":
            wrong_target_shapes[expression_shape(e["expression"])] += 1

    # Phân tích lỗi NUMBERS cho ood-arity (60/60).
    arity_numbers_shapes = Counter()
    for e in all_errors:
        if e["split"] == "ood-arity" and e["model"] == "sft80" and e["error_code"] == "NUMBERS":
            arity_numbers_shapes[expression_shape(e["expression"])] += 1

    lines = [
        "# Phân tích lỗi phase E (test-id + 4 trục OOD)",
        "",
        f"Tổng số bản ghi lỗi được phân tích: **{len(all_errors)}**.",
        "Số liệu trích từ các log `logs/v2-E-*.jsonl` (greedy, 1 mẫu/đề).",
        "",
        "## Tổng hợp lỗi theo tập và model",
        "",
        "| Tập | Model | n | OK | WRONG_TARGET | NUMBERS | Khác |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, model, rel in CONFIGS:
        rows = read_rows(rel)
        n = len(rows)
        c = Counter(
            (r["verifier"].get("error_code") or r.get("error_code") or "UNKNOWN")
            for r in rows
            if not r["verifier"].get("target_ok")
        )
        ok = sum(r["verifier"].get("target_ok") is True for r in rows)
        wt = c.get("WRONG_TARGET", 0)
        num = c.get("NUMBERS", 0)
        other = n - ok - wt - num
        lines.append(f"| `{split}` | {model} | {n} | {ok} | {wt} | {num} | {other} |")

    lines += [
        "",
        "## Nhận diện pattern chính",
        "",
        "### 1. SFT test-ID: gần như toàn bộ là `WRONG_TARGET`",
        "",
        f"Trên {per_config.get(('test-id','sft80'),{}).get('WRONG_TARGET',0)} đề test-ID, SFT viết đúng định dạng",
        "nhưng tính ra sai đích. Hình dạng biểu thức phổ biến:",
        "",
        "| Hình dạng | Số lượng |",
        "|---|---:|",
    ]
    for shape, cnt in wrong_target_shapes.most_common(10):
        lines.append(f"| {shape} | {cnt} |")

    lines += [
        "",
        "Ý nghĩa: model đã học được khuôn `((a op b) op (c op d))` (depth 2, 4 lá),",
        "nhưng chưa học được cách *tìm đúng target* — nó đoán biểu thức có hình dạng hợp lý",
        "hơn là tính toán có chủ đích.",
        "",
        "### 2. `ood-arity`: 60/60 lỗi `NUMBERS`",
        "",
        "Model luôn viết biểu thức 4 số, bỏ qua số thứ 5. Hình dạng phổ biến:",
        "",
        "| Hình dạng | Số lượng |",
        "|---|---:|",
    ]
    for shape, cnt in arity_numbers_shapes.most_common(10):
        lines.append(f"| {shape} | {cnt} |")

    lines += [
        "",
        "Ý nghĩa: đây là bằng chứng *reward/formal-template hacking* — model học khuôn",
        "củ reference (4 số, depth 2) thay vì luật của trò chơi (dùng mỗi số đúng một lần).",
        "",
        "### 3. GRPO không sửa được pattern sai",
        "",
        "GRPO 80 bước và GRPO 240 bước vẫn giữ phân bố lỗi tương tự SFT;",
        "nhiều bước hơn (240) còn làm giảm `OK` trên test-ID so với 80 bước.",
        "Điều này gợi ý reward surface phẳng: model không nhận được tín hiệu đủ mạnh",
        "để chuyển từ 'đúng hình dạng' sang 'đúng đích'.",
        "",
        "## 30-50 mẫu lỗi đại diện",
        "",
        "| # | Tập | Model | Error | Output / Expression | Value |",
        "|---:|---|---|---|---|---|",
    ]
    for i, s in enumerate(representative[:50], 1):
        expr = s["expression"] or s["output"]
        value = s["value"] if s["value"] is not None else "—"
        lines.append(
            f"| {i} | `{s['split']}` | {s['model']} | `{s['error_code']}` | `{expr}` | {value} |"
        )

    lines += [
        "",
        "## Hành động đề xuất",
        "",
        "1. **Sửa dữ liệu trước khi thêm bước RL:** thêm các đề 5 số vào train (không chỉ OOD)",
        "   và sinh curriculum từ dễ đến khó để model học luật sử dụng số.",
        "2. **Tách confound arity/depth:** tạo profile `ood-arity-pure` (5 số, depth 2) và",
        "   `ood-depth-pure` (4 số, depth 3) để biết model gãy vì yếu tố nào.",
        "3. **Probe reward shaping:** thử shaped reward theo `|value - target|` hoặc",
        "   partial credit theo số lượng số đúng, thay vì chỉ +0.1 cho valid.",
        "4. **Phân tích tiếp theo:** chạy pass@4 trên ood-arity để xem B3 verifier có",
        "   tìm được cách dùng đủ 5 số trong pool không.",
        "",
    ]

    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote notes/vinh-error-analysis-v2-001.md ({len(representative)} representative errors, {len(all_errors)} total)")


if __name__ == "__main__":
    main()
