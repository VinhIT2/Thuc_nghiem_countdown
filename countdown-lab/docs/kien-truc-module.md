# Kiến trúc module — Countdown RLVR lab

**Tài liệu đọc lại cho người mới / người kiểm định sản phẩm**

| | |
|---|---|
| Repo | `github.com/VinhIT2/Thuc_nghiem_countdown` |
| Commit làm tài liệu này | `8691169` |
| Phạm vi | `countdown-lab/` — 13 module Python, 818 dòng, 45 unit test |
| Ngày đối chiếu số liệu | 2026-11-28 |
| Mô hình | `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Máy đo | RTX 3050 4 GB, cap 35 W, Python 3.13.12 |

## Mục lục

[TOC]

## Cách đọc

- **Phần A** trả lời "project này là gì, có gì, làm được gì". Đọc 10 phút.
- **Phần B** đi từng module theo thứ tự module dưới *nuôi* module trên. Đây là phần chính.
- **Phần C** là bảng tra nhanh + lệnh tự kiểm chứng + việc còn lại.

Mọi dòng có dạng `src/parser.py:27` là **số dòng thật** trong mã nguồn, mở file ra đối chiếu được ngay.

---

# PHẦN A — TOÀN CẢNH

## A.1. Sáu tầng và chiều phụ thuộc

```
TẦNG 6  notes/ configs/ logs/            bằng chứng: mỗi kết luận truy ngược được về lệnh + hash
TẦNG 5  src/sft/ src/grpo/ training_common   thay đổi trọng số (LoRA)
TẦNG 4  src/eval.py                      ước lượng: pass@k, CI bootstrap, từ chối dữ liệu bẩn
TẦNG 3  src/baseline.py src/prompts.py   sinh văn bản: B0 B1 B2 B3
TẦNG 2  src/generator.py data*/          đề bài + split + manifest chống leakage
TẦNG 1  src/parser.py src/verifier.py src/reward.py     LUẬT CHƠI — đúng/sai do code quyết
TẦNG 0  .venv + requirements + hardware  môi trường tái lập được
```

Chiều phụ thuộc chỉ đi một chiều: tầng trên gọi tầng dưới, không bao giờ ngược lại. Vì vậy **toàn bộ tầng 1–2–4 chạy được trên CPU không cần torch** (`requirements-core.txt` chỉ có 1 dòng `pytest==8.3.5`), và đây là chủ ý thiết kế: kiểm định được "luật chấm" trước khi chạm GPU.

## A.2. Mô hình và phần được huấn luyện

```
Qwen2.5-0.5B-Instruct   494,573,440 tham số — ĐÓNG BĂNG 100%
└── LoRA adapter (phần DUY NHẤT đổi)
    r=8, alpha=16, dropout=0.05, bias="none"
    target_modules: q_proj, v_proj   (chỉ 2/7 loại tuyến tính)
    24 layer · hidden 896 · 14 head × 64 · 2 KV-head
    ⇒ 540,672 tham số huấn luyện = 0.109% toàn mô hình
```

Nghĩa vụ kiểm toán: "training" ở đây = học ~0.54 M tham số cộng thêm vào Q và V. Adapter chỉ **2.1 MB**. Vì base đóng băng, mọi so sánh B0↔B5 là cùng một nền, và `baseline.py:35` bắt pin SHA-40-ký-tự của base để không ai so sánh hai phiên bản model khác nhau.

## A.3. Project này đã làm được gì (số liệu đã đóng băng, validation 40 đề)

| Mã | Cấu hình |valid | pfail | pass@1 | CI 95% |
|---|---|---|---|---|---|
| B0 | model gốc, direct, 1 mẫu greedy | 0.000 | 1.000 | 0.000 | [0, 0] |
| B1 | model gốc, few-shot, 1 mẫu | 0.425 | — | 0.025 | — |
| POOL | model gốc, few-shot, N=4 | 0.419 | — | pass@4 = **0.000** (cả 2 seed) | — |
| B2 | pool N=4, majority vote | 0.900 | — | 0.050 | — |
| B3 | pool N=4, verifier chọn | 0.900 | — | **0.000** | — |
| **B4** | **SFT-LoRA 80 bước / 320 đề, greedy** | **0.975** | **0.000** | **0.175** | [0.075, 0.300] |
| B5 | GRPO binary 80 bước, greedy | 0.975 | 0.000 | 0.175 | [0.075, 0.300] |
| B5' | GRPO binary **240 bước** | 0.975 | 0.000 | **0.100** ↓ | — |

Bốn kết luận đã có bằng chứng:

1. **Mua thêm mẫu không cứu được model chưa biết khuôn.** B3 = 0.000 trên cả hai seed ⇒ hết đường ở tầng inference, đó là lý do RLVR có lý do tồn tại.
2. **Số bước mua định dạng; dữ liệu mua độ chính xác.** Control 96 đề vs 320 đề, *cùng* 80 bước: `valid` bằng nhau chính xác 0.975, `pass@1` 0.075 vs 0.175 (Fisher p ≈ 0.36 — bằng chứng hướng).
3. **`eval_loss` không chọn được checkpoint.** Hai control lệch loss 0.004 nhưng lệch số đề giải được 2.3 lần. Rule của thầy: *final-adapter không tự động là model tốt nhất*.
4. **Nút thắt RLVR là mật độ tín hiệu, không phải compute.** `group_variance_rate = 0.175` ⇒ 82% bước không có gradient; chạy gấp 3 bước thì accuracy **giảm** và KL còn ổn định hơn ⇒ không sụp vì drift mà vì đi lang thang.

Chi phí thật: SFT 1 epoch **176 s**, peak allocated **1.23 GB**; GRPO 80 bước ~220 s, 1.15 GB. Không OOM trên 4 GB.

---

# PHẦN B — TỪNG MODULE

## B.1. Ba file `__init__.py` (0 dòng)

Rỗng, chỉ để `src/`, `src/sft/`, `src/grpo/` thành Python package, nhờ vậy import tương đối (`from .parser import`) và `python -m src.baseline` hoạt động.

> **Bẫy người mới:** phải chạy từ `countdown-lab/` với `python -m src.xxx`. Lệnh `python src/baseline.py` chết vì `attempted relative import`. (Riêng `grpo/train.py` dùng import tuyệt đối `from src...` — hai trainer viết ở hai thời điểm.)

## B.2. `src/parser.py` (42 dòng) — văn bản thô → cây, hoặc từ chối

```python
VERSION = "parser-v1"
MAX_OUTPUT, MAX_EXPR, MAX_NODES = 8192, 512, 128          # :5
ALLOWED = {Expression, BinOp, UnaryOp, Constant, Add, Sub, Mult, Div, USub}   # :6-7
```

**Điểm hay nhất: class `ParseError` (`:9-14`) mang theo hai cờ, không chỉ mã lỗi.**

| Mã | `parse_ok` | `operators_ok` | Nghĩa |
|---|---|---|---|
| `OUTPUT_LIMIT MARKER_COUNT FINAL_LINE EXPR_LIMIT TOKEN LITERAL_LIMIT SYNTAX` | **False** | False | không đọc ra biểu thức nào |
| `NODE_LIMIT OPERATOR LITERAL` | **True** | **False** | đọc được, nhưng bên trong có thứ cấm |

Vì sao phải tách? `eval.py:59` tính `parse_failure_rate` chỉ đếm `not parse_ok`. Gộp `OPERATOR` vào sẽ đổ lỗi "model không biết viết format" cho một model viết đúng format nhưng dùng `//`. Trong pilot GRPO, `parse_failure_rate 0.250` gồm 3 lỗi **TOKEN** — con số đó chỉ có nghĩa nhờ hai cờ này.

**Chín cổng, theo đúng thứ tự đánh giá:**

```
:17  len(text) > 8192 hoặc không phải str ......... OUTPUT_LIMIT
:19  text.count("FINAL:") != 1 ................... MARKER_COUNT
:21  expr = text.split("FINAL:",1)[1].strip(" \t\r\n")
:22  expr rỗng, hoặc còn \n / \r ................. FINAL_LINE
:24  len(expr) > 512 ............................. EXPR_LIMIT
:27  re.fullmatch(r"[0-9+*/() \t\-]+") ........... TOKEN
:29  có số > 6 chữ số ............................ LITERAL_LIMIT
:31  ast.parse(mode="eval") ...................... SYNTAX
:36  số node > 128 ............................... NODE_LIMIT   (parse_ok=True)
:38  node không thuộc ALLOWED .................... OPERATOR     (parse_ok=True)
:40  Constant không phải int ..................... LITERAL      (parse_ok=True)
```

Ba điều cần hiểu sâu:

1. **Regex (`:27`) chạy trước AST, và đó là chỗ chặn chèn code.** `sum([2,3,7,10])` chết ở `TOKEN` chứ không phải `OPERATOR`, vì `s u m [ ] ,` không thuộc bảng ký tự được phép. `__import__('os')` cũng vậy. Độc hại **không bao giờ tới được** `ast.parse` — đây là *fail-closed by alphabet*, đáng học hơn cả whitelist node.
2. **Regex không chặn được toán tử, nên mới cần whitelist node.** `//` gồm toàn ký tự hợp lệ, `ast.parse` chấp nhận → node `FloorDiv` → không thuộc `ALLOWED` → `OPERATOR`. `**` → `Pow`, cũng chết. Hai lớp bổ sung nhau: alphabet bắt *ngôn ngữ*, AST whitelist bắt *cấu trúc*.
3. **`split("FINAL:",1)[1]` nghĩa là phần reasoning phía trước được phép có.** Test `" reasoning\nFINAL: \t(10-3)*7-2 \n"` cho `valid=True`. Nhưng **chỉ một marker**: model ghi `FINAL:` trong lúc suy luận rồi ghi đáp án thật ở cuối thì chết `MARKER_COUNT` dù đáp án đúng. Đây là cơ chế mất điểm thật.

## B.3. `src/verifier.py` (53 dòng) — chấm bằng số học chính xác

Hàm duy nhất `verify(text, numbers, target)` trả dict **luôn đủ 8 khóa** (`:9-11`), kể cả khi fail sớm ⇒ `eval.py` và `grpo/train.py` đọc khóa không bao giờ `KeyError` giữa run dài.

```
:12-15  kiểm tra ĐỀ BÀI ......................... BAD_PROBLEM
        2 ≤ len(numbers) ≤ 6, type(x) is int, 1..999_999; target int 1..10^9
:17-21  gọi parser .............................. sao chép parse_ok/operators_ok/error_code
:23-26  Counter(used) != Counter(numbers) ....... NUMBERS
:28-50  tính .................................... DIV_ZERO | VALUE_LIMIT
:51-52  so đích ................................. valid=True, target_ok, error_code=None|WRONG_TARGET
```

- **`type(x) is not int` (`:13`) là so sánh identity, không phải `isinstance`** ⇒ từ chối `True` (vì `bool` là subclass của `int`) và từ chối `numpy.int64`. Test `verify("FINAL: 1+2",[True,2],3)` → `BAD_PROBLEM` chốt hành vi này. Ai nạp dataset bằng pandas sẽ chết ngay, và chết *rõ ràng*.
- **`Counter` (`:24`) là toàn bộ "luật đếm số"** — mỗi số dùng đúng một lần, kể cả số trùng. Chặn mánh `+0`: `(10-3)*7-2+0` → `NUMBERS`.
- **`Fraction` (`:32`), không float.** `(6/3)/(2/4) = 4` chính xác tuyệt đối. Tử/số mẫu vượt `2^128` (`:40`) → `VALUE_LIMIT`; `RecursionError` cũng gom vào đó.
- **`valid` ≠ `target_ok` (`:51`).** `valid=True, target_ok=False` = "đúng luật, sai đáp án" (`WRONG_TARGET`). Đây chính là trục tách *định dạng* khỏi *năng lực*; reward `shaped` trị giá 0.1 dựa trên `valid` đơn lẻ.

**Vì sao tầng này quyết định cả project:** `verify()` được gọi ở **4 nơi** — kiểm từng reference khi sinh data (`generator.py:29`), chấm từng output ngay khi sinh (`baseline.py:75`), **chấm lại** khi đo (`eval.py:35`), và làm reward lúc train (`grpo/train.py:68`). Một lỗi trong 53 dòng này làm mọi con số phía trên vô nghĩa. Đó là lý do nó là module được test kỹ nhất.

## B.4. `src/reward.py` (6 dòng) — chỗ duy nhất có thể gian lận

```python
def score(result, mode="binary"):
    if mode not in {"binary","shaped"}: raise ValueError("Unknown reward mode")
    if result["valid"] and result["target_ok"]: return 1.0
    return 0.1 if mode == "shaped" and result["valid"] else 0.0
```

1. Là **hàm thuần của dict verifier** ⇒ nghiên cứu reward hacking **không cần GPU**. Đổi đúng 1 dòng config là có phép thử cô lập.
2. `0.1` là toàn bộ rủi ro: sau 80 bước GRPO, `binary` → `shaped` cho `reward_mean` 0.050 → **0.136** nhưng `solve_rate` **0.050 → 0.050**. Tách số học `0.050×1.0 + 0.875×0.1 = 0.1375 ≈ 0.136` ⇒ **64% phần thưởng tăng thêm là tiền mua định dạng**. Protocol cuối giữ `binary`.
3. Hợp đồng bị khóa bằng test chạy cho **cả 25 case**: `score(r) == float(valid and correct)` và `score(r,"shaped") == (1.0 | .1 | 0)`.

## B.5. `src/prompts.py` (15 dòng) — spec viết bằng lời, code thi hành bằng cổng

```
system: "Use every supplied positive integer exactly once (including repeats).
         Allowed: + - * /, parentheses, unary minus; exact rational arithmetic.
         No other numbers, functions, or zero division. End with exactly one line
         FINAL: expression. Do not write anything after it."
user:   "Numbers: [2, 3, 7, 10]; target: 47"
```

Nguyên tắc: **mọi mệnh đề trong prompt phải có một dòng code cưỡng chế.**

| Mệnh đề | Nơi cưỡng chế | Mã lỗi |
|---|---|---|
| positive integer | `verifier.py:12-14` | `BAD_PROBLEM` |
| exactly once (including repeats) | `verifier.py:24` | `NUMBERS` |
| allowed operators | `parser.py:6-7` | `OPERATOR` |
| no other numbers | `parser.py:27,29,40` | `TOKEN` / `LITERAL_LIMIT` / `LITERAL` |
| no functions | `parser.py:27` | `TOKEN` |
| exact rational arithmetic | `verifier.py:32` | — |
| no zero division | `verifier.py:45` | `DIV_ZERO` |
| exactly one FINAL line | `parser.py:19` | `MARKER_COUNT` |
| nothing after it | `parser.py:22-23` | `FINAL_LINE` |

**Few-shot (`:10-13`) dùng đề 3 số** (`[1,2,3]→7`, `[2,4,6]→1`) — comment `:9` nói rõ: *không trùng hình thức với đề ID 4 số hay OOD 5 số*. Nếu ví dụ 4 số thì B1 không còn là "prompt có ví dụ" nữa mà thành "prompt dạy đúng khuôn đang test" ⇒ mất ý nghĩa so sánh B0-vs-B1.

**Bất đối xứng phải ghi nhận:** prompt *không* nói trần độ dài. `MAX_OUTPUT/EXPR/NODE` và trần 6 chữ số tồn tại trong code mà model không được báo trước ⇒ câu trả lời hợp lệ nhưng dài vẫn bị loại.

## B.6. `src/generator.py` (169 dòng) — đề đến từ đâu và không thể bị sửa

Module lớn nhất, làm hai việc: **thuật toán** + **cơ quan cấp phát bằng chứng**.

### Nhóm hàm danh tính (`:13-32`)

```python
canonical_key(n,t) = json.dumps([sorted(n), t], separators=(",",":"))   # :13
assert_dataset_valid(rows) -> keys                                     # :22-32
```

- `sorted()` ⇒ `[2,3,7,10]` và `[10,7,3,2]` với cùng target là **một đề**. Không có chi tiết này thì chống leakage vô nghĩa.
- `assert_dataset_valid` làm 3 việc trong 10 dòng: chặn trùng key **hoặc** trùng id; **chạy verifier thật** lên từng `reference_expression`; trả tập key để nối vào `exclude`. Được gọi ở **6 điểm** (`generator:127,137,146`, `baseline:40`, `eval:22`, `training_common:27`) ⇒ mọi ngách dự án tự kiểm dataset trước khi dùng.
- `key_hash` (`:16`) **được định nghĩa nhưng chưa từng được gọi** — dead code, một phát hiện kiểm định. Manifest ghi sha256 theo *cả file* chứ không theo *từng key*.

### Nhóm hàm hình học (`:34-92`)

```python
features(expr) -> (value: Fraction, depth: int, has_fraction: bool)    # :34-45
random_expression(numbers, rng, deep=False)                            # :57-66
solve(numbers, target, accept=None)                                    # :68-85
matches(expr, profile)                                                 # :87-92
```

- `depth`: lá = 0, node = `1 + max(con)`. 4 số: cây cân `(a∘b)∘(c∘d)` → depth 2; cây lệch `((a∘b)∘c)∘d` → depth 3.
- `has_fraction`: `fa or fb or v.denominator != 1` — là **phân số trung gian**, không phải kết quả cuối. Đây là định nghĩa độ khó của cả project, nằm trong một dòng.
- `random_expression`: `mid = len-1 if deep else len//2` (`:62`) — một biến `deep` sinh ra hai họ hình dạng.
- `solve`: vét cạn mọi cặp × 6 phép. Comment `:69` giải thích **không memo theo giá trị**, vì memo gộp các nhánh cùng giá trị nhưng khác hình dạng mà `accept` cần. Chọn chậm-đúng thay vì nhanh-sai.
- `matches`: **toàn bộ OOD là 4 dòng điều kiện trên (depth, frac)** — OOD khác nhau ở *cấu trúc cây đáp án*, không ở "khó hơn".

| Profile | Số | Khoảng | Điều kiện reference |
|---|---|---|---|
| `id` | 4 | 1..10 | `depth==2`, không phân số |
| `ood-range` | 4 | **11..20** | như id |
| `ood-arity` | **5** | 1..10 | `depth==3` |
| `ood-fraction` | 4 | 1..10 | `depth==2` **và có phân số** |
| `ood-depth` | 4 | 1..10 | `depth==3` |

> **Điểm yếu phương pháp đã tự phát hiện:** `ood-arity` đổi **hai biến cùng lúc** — `arity=5` (`:102`) **và** `depth==3` (`:89`) ⇒ chưa tách được "5 số khó" hay "cây sâu 3 khó". Hướng gỡ: `data-v3` profile 5 số + depth 2. Kết luận E: model gãy thật ở **arity** (`valid 0/60`, Fisher p = 7.3e-29), còn **range** không khác ID (p = 0.31).

### Dây chuyền sản xuất (`:94-159`)

`generate()` (`:94-128`): whitelist profile/method → chặn `solver` cho `ood-arity` (`:98`) → một `random.Random(seed)` duy nhất → `seen = set(exclude)` → trần `count*2000`_attempt → lọc nguyên & 1≤value≤200 → lọc `matches` → lọc trùng key → thiếu là `RuntimeError`, không im lặng sinh ít hơn.

`build()` (`:130-159`) — mỗi dòng là một kiểm soát:

| Dòng | Hành vi | Ý nghĩa kiểm toán |
|---|---|---|
| `:132` | `id` bắt `count ≥ 20` | validation/test không được rỗng |
| `:134` | OOD bắt truyền `--exclude` | không thể tạo OOD mà không loại đề ID |
| `:137` | file exclude được verify lại | không trỏ vào dataset hỏng rồi bảo "đã loại" |
| `:140` | shuffle bằng `Random(seed+1)` | seed xáo ≠ seed sinh đề ⇒ "96 dòng đầu" xác định (dùng cho control) |
| `:141` | `int(count*.8)`, `int(count*.9)` | split 80/10/10, làm tròn xuống, luôn xác định |
| `:145` | `id=f"{split}-{i:06d}"` | **id mã hóa split** — `grpo/train.py:74` và `eval.py:33` dựa vào đây |
| `:146` | assert **gộp cả 3 nhóm** | train/validation/test độc lập với nhau, không chỉ từng cái |
| `:152` | `excluded_hashes` | bằng chứng "loại đúng phiên bản file" |
| `:153` | sha256 + số dòng từng file | dataset tự đối chiếu được |
| `:155` | `FileExistsError` | **không sửa được dataset đã đóng băng** |
| `:158` | `newline="\n"` | ghép `.gitattributes *.jsonl -text`; nếu `core.autocrlf=true` đổi byte thì **mọi sha256 ở trên vỡ** |

> **Rủi ro cố hữu đã đo:** 4 số lấy từ 1..10 chỉ có `C(13,4) = 715` bộ. `data-v2` đã dùng **296 (41%)** ⇒ `v2/train` trùng 1 đề với `v1/test-id`, `v2/validation` trùng 2 đề `v1/train`. Khái niệm "test giữ riêng" **cạn dần theo mỗi thế hệ dữ liệu** — phải khai báo trong dataset card, không được giả vờ các thế hệ độc lập.

## B.7. `src/baseline.py` (91 dòng) — sinh mẫu + chấm + ghi log mà `eval` kiểm lại được

### `select()` (`:11-21`) — 11 dòng chứa cả B2 và B3

```python
valid = [r for r in pool if r["verifier"]["valid"]]
if method == "B3":
    correct = [r for r in valid if r["verifier"]["target_ok"]]
    return (correct or valid or pool)[0]                     # :15
if method != "B2": raise ValueError(method)
if not valid: return pool[0]
counts = Counter(r["verifier"]["value"] for r in valid)      # :18
best = max(counts.values())
return next(r for r in valid if counts[r["verifier"]["value"]] == best)   # :21
```

1. **`(correct or valid or pool)[0]` là bậc thang ưu tiên, KHÔNG phải oracle.** B3 không quét tìm cái đúng; nó lấy bản ghi *đầu tiên* trong hạng cao nhất khả dụng. Pool không có nghiệm đúng ⇒ B3 chọn bản ghi hợp lệ đầu tiên (sai nhưng đúng khuôn). Vậy B3 là trần **đo được**, không phải trần lý thuyết. Test `test_vote_not_oracle` dựng pool đa số sai để chứng minh B2 chọn sai còn B3 chọn đúng.
2. **B2 bỏ phiếu theo `value`, không theo biểu thức.** Hai biểu thức khác nhau cùng ra 47 là **một phiếu** — định nghĩa đúng của self-consistency.
3. **B2 chỉ bỏ phiếu trong `valid`** ⇒ pool toàn sai khuôn thì B2 = `pool[0]`.

Số thật: **B2 < B3 lặp có hệ thống** (0.050 vs 0.100; pilot 0.000 vs 0.083). Giải thích: model đã fine-tune theo một khuôn tham chiếu thì phương án *sai cùng một lỗi hệ thống* chiếm đa số ⇒ majority vote **phóng đại thiên kiến**, chỉ kiểm chứng còn giá trị.

### `main()` (`:23-90`) — cổng trước, rồi mới chạm torch

```
:34  n ≥ 1, max_new_tokens ≥ 1
:35  revision đúng 40 ký tự hex — "Pin exact model commit, not main"
:37  đường dẫn output PHẢI mới (gồm .manifest.json và .B2/.B3.selected.jsonl)
:40  đọc dataset + assert_dataset_valid
:41  import torch/transformers/peft   ← SAU mọi validate
```

Thứ tự đó là chủ ý: `baseline.py` **import được mà không cần torch**, nên `tests/test_pipeline.py` import `select` an toàn trên máy CPU.

```
:44-45  cpu→fp32; cuda→bf16 nếu GPU hỗ trợ, ngược lại fp16
:46-47  tokenizer, pad_token = eos_token
:48-49  model; NẾU --adapter: model = PeftModel.from_pretrained(model, adapter)   ← ranh giới B0 ↔ B4/B5
:52-55  manifest: vars(args) + device + dtype + verifier_version + dataset_sha256
        + timing: "generate wall-time with GPU synchronization; excludes loading/tokenization"
:58     out.open("x") — exclusive create, cổng thứ hai
:60     apply_chat_template(build_prompt(row,style), add_generation_prompt=True)  ← y hệt lúc train
:64     seed = a.seed + idx*a.n + j                       ← chạy lại = từng ký tự giống hệt
:66     sampled = a.sample or a.n > 1                     ← CÔNG TẮC ĐỊNH ĐOẠT KẾT LUẬN
:69-72  synchronize trước-sau, time.perf_counter()
:73-74  cắt đúng phần sinh, decode skip_special_tokens=True
:79     method tự suy B0/B1/POOL — không khai gian bằng tay được
:81     f.write(...); f.flush() từng dòng                 ← crash-safe
```

`:66` đáng chú ý nhất: N=1 không kèm `--sample` là **greedy**. Cùng adapter SFT-ckpt80: greedy 1 mẫu = **0.175**, sampling temp 0.8 × N=4 = **0.100**. Sampling *phá* mode mà SFT dồn xác suất vào ⇒ mọi so sánh phải cùng chế độ giải mã. Protocol đã khóa: **greedy 1 mẫu làm số chính** (đúng hơn và rẻ hơn 3.4×).

`:81` flush từng dòng ⇒ run chết giữa chừng vẫn còn dữ liệu, và `eval.py:38` sẽ **từ chối** file thiếu đề thay vì âm thầm tính trên phần có.

Đoạn chọn (`:82-90`): bản ghi selected có `sample_index=0`, giữ `chosen_sample_index`, `selection_budget=N`, và **`tokens`/`seconds` = tổng cả pool** ⇒ chi phí B3 là chi phí N mẫu, không được đặt cạnh run 1 mẫu.

## B.8. `src/eval.py` (81 dòng) — ước lượng, CI, và từ chối dữ liệu bẩn

```python
def pass_k(n,c,k):                                    # :10-12
    return 1.0 if n-c < k else 1.0 - comb(n-c,k)/comb(n,k)
def bootstrap(values, seed=42, repeats=2000):         # :14-17  rút lại CỠ MẪU = số đề
```

- **pass@k dùng estimator không chệch**, không phải `c/n`. Test tự tay: n=4, c=1, k=2 → `1 − C(3,2)/C(4,2) = 0.5`.
- **CI bootstrap theo đơn vị đề.** `:64` ghi thẳng vào JSON: `bootstrap_unit="problem ID; uncertainty across problems, not training seeds"`. Đây là chỗ đọc sai nhiều nhất: CI [0, 0.25] **không** nghĩa là "phương pháp bấp bênh", mà là "40 đề quá nhỏ". Pilot 12 đề trả giá đúng chỗ này — bốn cấu hình cùng "1/12 đề đúng" nhưng là **4 đề khác nhau**, nên mọi chênh 0.083 vs 0.000 đều là nhiễu.

**Mười hai cổng từ chối trước khi tính bất kỳ số nào:**

```
:20  expected_n/selection_budget dương, đúng kiểu
:22  assert_dataset_valid(dataset)          ← kiểm dataset NGAY LÚC ĐO
:24  log/dataset rỗng
:25  không được lẫn method/config/split trong một log
:30  problem_id phải có trong dataset; sample_index phải là int ≥ 0
:32  trùng (problem_id, sample_index)
:33  split trong log phải khớp dataset      ← chặn "dùng log test chấm như validation"
:36  verify LẠI output — lệch r["verifier"] → "Stale or inconsistent verifier result"
:37  tokens ≥ 0, seconds ≥ 0                ← ⚠ chỉ chặn số ÂM
:38  thiếu problem ID
:40  mọi đề phải có cùng số mẫu, và khớp expected_n "Locked inference plan"
:44  sample_index phải liên tục {0..n-1}
:47  selection_budget đồng nhất và khớp kế hoạch đã khóa
:49  log selected phải 1 bản ghi/đề, method ∈ {B2,B3}
```

**:36 là cửa làm log thành tự-kiểm-chứng** — nhưng *chỉ* với trường suy ra được từ `output`. `tokens` và `seconds` thì không: cửa `:37` chỉ chặn số âm, nên một bản ghi `seconds = 34359.66` lọt qua và kéo `mean_seconds_per_problem` thành 868.88 (median thật 1.25) vì **máy ngủ qua đêm** và `time.perf_counter()` trên Windows vẫn đếm khi suspend. **Không sửa log thô** — `eval.py` không verify `seconds` nên sửa xong không ai phát hiện, đó là gian lận theo định nghĩa. Cách đúng: đổi estimator sang median/trimmed + dùng replicate sạch (seed 1234: 3.56 s/đề) + ghi chú vào card.

**Invariant tự phá để kiểm tra pipeline:** `selected_success_rate` của B3 **bắt buộc bằng** `pass@N` của cùng pool. Đã khớp 3 lần (SFT-v2 pool4: cả hai 0.100). Lệch ⇒ parser hoặc selection có bug.

`main()` (`:71-81`): `--expected-n` **không có default** ⇒ buộc người đo khai báo kế hoạch đã khóa; `out.exists()` → `FileExistsError` ⇒ metrics không ghi đè được.

## B.9. `src/training_common.py` (71 dòng) — cổng chung cho mọi lần train

```python
EXPECTED = {torch 2.6.0, transformers 4.49.0, trl 0.15.2, peft 0.14.0, datasets 3.3.2, accelerate 1.4.0}
```

`prepare()` (`:14-48`) làm 8 việc theo thứ tự:

```
:17  importlib.metadata.version(p).split("+")[0] == mong muốn   ← ⚠ BLIND SPOT
:21  torch.cuda.is_available()
:22  revision khớp [0-9a-f]{40}
:24  output_dir đã tồn tại → FileExistsError "never overwrite a run"
:27  assert_dataset_valid(train+val)   ← Gộp, nên trùng cross-split bị bắt
:29  mọi dòng train split=="train", val=="validation"   ← chặn nạp test vào trainer
:32  precision ∈ {bf16,fp16,fp32}, bf16 phải được GPU hỗ trợ
:42  ghi manifest.json TRƯỚC khi train (kèm data_hashes + checkpoint_rule)
```

**`split("+")[0]` ở `:18` là blind spot đáng giá nhất của module.** `version("torch")` trả `"2.6.0+cpu"` → cắt thành `"2.6.0"` → **đỗ kiểm tra pin dù đang là bản CPU**. Lý do cắt là chính đáng (không muốn pin nhãn local), hậu quả là cổng phiên bản mù với đúng kiểu hỏng phổ biến nhất trên Windows. Người duy nhất bắt được là `:21`. Kèm theo: `pip install torch==2.6.0` *không* nâng lên bản CUDA vì PEP 440 cho `2.6.0+cpu` thỏa ràng buộc — phải dùng `--index-url .../whl/cu124`.

**`checkpoint_rule` (`:45`)** ghi nguyên văn vào manifest: *"evaluate saved checkpoints on validation externally; final-adapter is NOT automatically best"*. Đã được chứng minh bằng số: control 96 đề vs 320 đề có `eval_loss` 0.4007 vs 0.3964 (lệch **0.004**) trong khi số đề giải được 3 vs 7 (lệch **2.3 lần**). Pilot SFT-epoch1 còn tệ hơn: loss giảm đơn điệu 0.916/0.644/0.558/0.550 nên **không phân biệt được** checkpoint nào.

`training_args()` (`:50-61`) — ba giá trị **cứng** không đọc từ config, đều là quyết định phương pháp:

| Khóa | Giá trị | Hàm ý |
|---|---|---|
| `eval_strategy`/`save_strategy` | `"steps"` | buộc checkpoint định kỳ |
| `report_to` | `"none"` | không gửi telemetry; bằng chứng nằm lại repo |
| `load_best_model_at_end` | **`False`** | **không để trainer tự chọn model** ⇒ buộc đánh giá bên ngoài, khớp `checkpoint_rule` |
| `gradient_checkpointing_kwargs` | `use_reentrant=False` | yêu cầu của LoRA+PEFT |

`save_run()` (`:63-71`) được gọi trong `finally:` của **cả hai trainer** ⇒ run bị gián đoạn vẫn ghi `final-adapter` + `runtime.json` (`wall_seconds`, `peak_allocated_bytes`, `peak_reserved_bytes`, kèm `warning`). Tốt cho giám sát, nhưng có mặt trái: `final-adapter` của run chết giữa chừng **trông hệt** run thành công — phân biệt bằng `runtime.json` + `trainer_state.json`.

## B.10. `src/sft/train.py` (60 dòng) — dạy khuôn, chỉ học phần được phép học

### `encode_rows()` (`:25-40`) — trái tim của module

```python
prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)      # :29
full   = tok.apply_chat_template(messages + [{"role":"assistant",
                    "content":"FINAL: " + row["reference_expression"]}],
                    tokenize=False, add_generation_prompt=False)                             # :30-31
if ids[:len(prefix_ids)] != prefix_ids: raise "Chat token boundary mismatch"                 # :34
if len(ids) > max_seq_length or len(ids) <= len(prefix_ids):
    raise "Too long or empty target; do not silently truncate FINAL"                         # :36-37
labels = [-100]*len(prefix_ids) + ids[len(prefix_ids):]                                      # :39
```

1. **Mã hóa bằng `tokenize=False` rồi tự tokenize** để so sánh tiền tố chính xác bằng list int.
2. **Assert tiền tố (`:34`) chống "học nhầm chỗ".** Template đổi chỗ một ký tự `\n` sẽ làm mặt nạ lệch ⇒ model học cả ký tự của prompt. Không có assert thì *không ai phát hiện*, chỉ thấy loss thấp bất thường rồi model dở.
3. **`-100` = `IGNORE_INDEX`** ⇒ prompt (system + few-shot + câu hỏi) không đóng góp loss. Model chỉ bị phạt trên `" FINAL: (10-3)*7-2"`. Đây chính là nghĩa của *completion-only SFT*.
4. **`:36-37` từ chối thay vì cắt.** Cắt đuôi biểu thức tạo mẫu huấn luyện `FINAL: (10-3)*7` — tức **dạy model viết biểu thức cụt**, đầu độc dữ liệu.

`CompletionCollator` (`:12-23`): pad phải, `attention_mask` thêm 0, `labels` thêm **-100** ⇒ padding không nhận gradient.

`main()` (`:42-59`):

```python
tok.padding_side = "right"                                                    # :46
lora = LoraConfig(task_type=CAUSAL_LM, bias="none", **c["lora"])             # :47  r/alpha/target từ YAML
args = SFTConfig(**training_args(c), max_seq_length=..., packing=False,
                 dataset_kwargs={"skip_prepare_dataset": True}, remove_unused_columns=False)
trainer = SFTTrainer(..., peft_config=lora, data_collator=CompletionCollator(tok))
trainer.model.print_trainable_parameters()                                    # :53
```

- **`padding_side="right"` ở SFT nhưng `"left"` ở GRPO** (`grpo/train.py:48`) — không phải tùy hứng: *huấn luyện* cần pad phải để thẳng hàng với labels; *sinh văn bản* cần pad trái để token cuối của prompt sát vị trí sinh. Đổi lộn là mất mẫu vô ích mà không báo lỗi rõ.
- SFT **truyền `peft_config`** (tạo adapter mới); GRPO **không truyền** (nạp adapter đã có). Khác biệt cố ý.
- `print_trainable_parameters()` in ra 540,672 / 0.109% — bằng chứng LoRA thật sự bật, không phải full-finetune ngầm.

**Số của module này:** 80 bước/320 đề → `valid 0.975`, `pfail 0.000`, `pass@1 0.175 [0.075, 0.300]`. Control 96 đề/cũng 80 bước → `valid 0.975` **bằng nhau chính xác** dù data chênh 3.3× ⇒ **định dạng mua bằng số bước, độ chính xác mua bằng dữ liệu.**

**Hệ quả không ai dự đoán trước:** SFT nhốt model vào **đúng hình cây depth-2** của reference (`generator.py:92`) ⇒ không sinh được dạng left-deep `(3*5*7)/1` mà model gốc tình cờ giải được. Lưu ý đây **không phải** mất đa dạng hình thức: số biểu thức khác nhau trung bình/4 mẫu của SFT là **4.00**, cao hơn base (3.83).

## B.11. `src/grpo/train.py` (99 dòng) — khuếch đại cái model đã tình cờ làm được

```
với mỗi batch:
 1. sinh G=4 completion cho CÙNG một đề (temperature 0.8, tự model, không có đáp án mẫu)
 2. verify từng completion → reward 0/1 (binary)
 3. advantage = (r − mean(r trong nhóm)) / std(r trong nhóm)   ← không value-critic, nên 4 GB chứa nổi
 4. gradient chỉ đẩy mẫu có advantage > 0
```

**Sáu cổng trước khi chạm GPU (`:37-46`):** `WORLD_SIZE == 1`; `G ≥ 2` và batch chia hết cho G (`:40` — đây là điều kiện **bản chất thuật toán**, vì nhóm bị cắt ngang two batches thì advantage tính trên nhóm giả); `reward_mode` whitelist; `use_vllm` bắt buộc `False`; **`adapter_config.base_model_name_or_path == c["model"]`** (`:45`) chặn nối chuỗi adapter may trên base khác.

```python
tok.padding_side = "left"                                                     # :48
model = PeftModel.from_pretrained(model, c["sft_adapter"], is_trainable=True) # :49
# KHÔNG truyền peft_config: adapter đã tồn tại.
# Reference KL của TRL 0.15.2 = model gốc khi TẮT ADAPTER, không phải snapshot SFT.   # :51-52
```

`:51-52` là ghi chú phương pháp quan trọng nhất file và **bắt buộc phải chép vào experiment card**: KL ở đây **kéo về Qwen gốc**, không kéo về điểm khởi đầu SFT. Đọc đường `kl` (0.46 → 1.10 ở pilot) phải theo nghĩa đó.

`AuditedGRPOTrainer` (`:15-25`) subclass chỉ để ghi `step-events.jsonl` — đếm *optimization batch thật*, khử trùng lặp bằng `_guide_diag_step` (vì gradient accumulation gọi `compute_loss` nhiều lần/step) và lọc forward lúc eval bằng `model.training`.

`completion_text` (`:27-32`) — 5 dòng chống im lặng: TRL đổi schema completion giữa các phiên bản (`str` ↔ `list[dict]`); nếu hàm mặc định trả `""` thì verifier cho `TOKEN` → reward toàn 0 → **GRPO học trong im lặng với thưởng bằng 0** và đường cong "phẳng" trông như bài toán khó. Ở đây nó **nổ**: `"Unexpected completion schema; inspect pinned TRL"`.

`countdown_reward` (`:63-87`) — ba lớp kiểm tra tính đúng nhóm, rồi ghi hai file bằng chứng:

```python
if not len(completions)==len(numbers)==len(target)==len(problem_id): raise "columns not aligned"  # :65
if len(rewards) % g: raise "Incomplete reward groups"                                              # :70
if len(set(problem_id[i:i+g])) != 1: raise "Unexpected group ordering"                             # :72
phase = "train" if all(x.startswith("train-") for x in problem_id) else "validation"               # :74
```

`:72` là cửa **đáng giá nhất của cả file**: GRPO chỉ hợp lệ nếu mỗi nhóm G bản ghi là **cùng một đề**. TRL đổi cách xếp batch thì advantage sẽ so reward của hai đề khác nhau — model học tín hiệu vô nghĩa mà số liệu vẫn "đẹp". Nó nổ thay vì học dở. `:74` phụ thuộc vào `id` có mã hóa split (`generator.py:145`).

Bảng chẩn đoán từ `reward-diagnostics.jsonl` — dùng để đọc **mọi** run GRPO:

| Field | Nghĩa | Ngưỡng lành | Số thật |
|---|---|---|---|
| `solve_rate` | xác suất sinh ra đáp án đúng | ≥ ~0.2 | **~0.025–0.06** |
| `group_variance_rate` | **tỉ lệ nhóm còn gradient** | ≥ ~0.5 | **0.175 (80b) / 0.20–0.24 (240b)** |
| `reward_mean` | trung bình thưởng | binary: **bằng đúng `solve_rate`** | 0.050; 0.0656/0.0563/0.0656 |
| `valid_rate` | định dạng | SFT lo phần này | 0.91–0.93 |
| `entropy` | `None` + `"not instrumented; do not substitute KL"` | — | bị khóa có chủ đích |

Hai file `reward-diagnostics.jsonl` và `reward-outputs.jsonl` (completion thô từng mẫu + verifier + reward, mở `"a"`) là lý do **kiểm định lại được kết luận mà không train lại** — chính nhờ nó mà phát hiện "3 adapter cho cùng bảng metrics" không phải bug: `sha256sum adapter_model.safetensors` khác nhau (`d96a159b…`, `6671f94e…`, `edbb5265…`), output thô chỉ trùng 27–35/40 đề, và **tập đề** giải được khác nhau (`{…,31}` vs `{4,…,35}`) ⇒ mỗi lần RL chỉ **trao đổi đúng 1 đề**. Aggregate metric trùng là **trùng hợp bộ đếm**.

`:98` in lời nhắc cuối: generation lúc eval *bên trong* trainer **không phải** protocol đã khóa (nó dùng temperature của config GRPO) ⇒ muốn có pass@1 chính thức phải chạy lại `baseline.py --adapter`.

## B.12. `tests/` (115 dòng, 45 test, 0.26 s, CPU thuần)

`test_verifier.py` = **27 test** (25 case tham số + 2). Mỗi case chốt **4 số cùng lúc**: `valid`, `target_ok`, `error_code`, `score()` hai chế độ. Các case biên đáng học:

| Input | Kết quả | Dạy gì |
|---|---|---|
| `"FINAL: " + "1"*9000` | `OUTPUT_LIMIT` | **thứ tự cổng**: trần độ dài văn bản thắng trần chữ số |
| `10//3+7+2` | `OPERATOR` | regex cho phép `/`; AST whitelist mới chặn |
| `2**3+7+10` | `OPERATOR` | `**` là hai ký tự `*`, vượt được regex |
| `sum([2,3,7,10])` | `TOKEN` | alphabet chặn trước AST ⇒ `__import__` cũng vậy |
| `1e1`, `0xA`, `10.0`, `True` | `TOKEN` ×4 | và `True` chứng minh `type(x) is int` |
| `(10−3)*7-2` | `TOKEN` | dấu trừ Unicode U+2212 — attack thật của model |
| `1000000+...` | `LITERAL_LIMIT` | 7 chữ số vs trần 6 |
| `2+3+7+10\nFINAL: 47` | `MARKER_COUNT` | hai marker |
| `10+3+7+2\nThanks` | `FINAL_LINE` | có chữ sau marker |
| `" reasoning\nFINAL: \t(10-3)*7-2 \n"` | **đúng** | CoT được phép, whitespace được strip |
| `(6/3)/(2/4)` | đúng | `Fraction` giữ độ chính xác |
| `(10-3)*7-2+0` | `NUMBERS` | mánh "thêm 0" bị chặn |

`test_pipeline.py` = **18 test**:

| Test | Nội dung | Vì sao là kiểm định chứ không phải smoke |
|---|---|---|
| `test_generator[5 profile]` | `rows == generate(...)` cùng seed | **tất định** — chạy lại ra y hệt, dataset không phải ăn may |
| `test_split_freeze` | build → 3 file, `FileExistsError` khi build lại, OOD disjoint với ID | đóng băng + chống leakage, cả hai chiều |
| `test_duplicate` | `assert_dataset_valid(rows+rows)` raise; key bất biến theo thứ tự | trùng đề theo nghĩa hình thức |
| `test_metric` | `pass@1==.25`, `pass@2==.5`, `pass_k(4,0,4)==0` | estimator đối chiếu tay |
| `test_vote_not_oracle` | B2 chọn `value=="22"` (sai), B3 `target_ok` | **B3 không phải oracle** |
| `test_bad_log[duplicate\|missing\|mixed\|stale\|k\|gap]` | 6 loại log hỏng → `ValueError` ×6 | cửa từ chối của `eval` có người canh |
| `test_uniform_truncation_rejected` | `evaluate(logs[:1], data, expected_n=4)` raise | **cắt log không được âm thầm thành điểm thấp** |
| `test_selected_budget` | log selected → `selected_success_rate`, không có `pass_at_1`; budget lệch → raise | hai nhánh metric tách biệt + khớp ngân sách khóa |

`test_bad_log[stale]` chính là đơn vị canh cho `eval.py:36`. **Không có test nào canh `seconds`** — đó không phải oversight nhỏ, đó là lý do toàn bộ chỉ tiêu chi phí của một run bị rác mà code không phát hiện được.

## B.13. `unpack.py` (16 dòng) + `countdown-code-bundle.json`

```python
path = (root / name).resolve()
if root not in path.parents or path.exists(): raise ValueError("Unsafe or existing path")
if not isinstance(content, str): raise TypeError(name)
# validate TẤT CẢ trước (vòng 1), rồi mới ghi (vòng 2)
```

Bốn chuyện, và là bản thu nhỏ của cả project: chặn path traversal; **không ghi đè file có sẵn** (cùng cơ chế với `generator.py:155`, `baseline.py:39`, `eval.py:77`); hai vòng lặp để không để lại nửa cây thư mục; kiểm kiểu nội dung.

**Bối cảnh cần biết:** mã nguồn thật **không nằm trong repo GitHub của tài liệu**. Repo docs của thầy có 51 file `.md` và **0 file `.py`**; 19 file Python nằm trong `<script type="application/json" id="code-bundle">` của trang lab, và `countdown-code-bundle.json` là bản trích ra. Vì vậy `git log` của repo **không** cho lịch sử code — chỉ cho lịch sử dựng thí nghiệm.

---

# PHẦN C — BẢNG TRA NHANH

## C.1. Mỗi module "không bao giờ được làm gì"

| Module | Bất biến | Chỗ enforce | Nếu vỡ |
|---|---|---|---|
| parser | không eval, không gọi hàm | whitelist alphabet + AST | code tùy ý chạy ⇒ reward giả |
| verifier | `valid` ≠ `target_ok` | dict tách trục | không đo được reward hacking |
| reward | chỉ đọc dict verifier | hàm thuần + 25 test | thưởng không kiểm chứng được |
| prompts | mọi mệnh đề có cổng code | bảng A.5 | model trừ điểm oan / ăn điểm lậu |
| generator | đề đã đóng băng không sửa được | `FileExistsError` + sha256 + canonical key | leakage không phát hiện được |
| baseline | model phải pin SHA; log mới; flush từng dòng | `:35` `:39` `:81` | so sánh hai phiên bản model với nhau |
| eval | log tự kiểm + kế hoạch đã khóa | `:36` `:42` `:47` | số đo tính từ dữ liệu hỏng/cắt/xén |
| training_common | không nạp test; không tự chọn model | `:29`; `load_best_model_at_end=False` | chọn model đã nhìn thấy đáp án |
| sft | chỉ học phần assistant; không cắt FINAL | `-100` mask; `:34`; `:36` | học cả prompt / học biểu thức cụt |
| grpo | nhóm G phải cùng một đề; schema phải quen | `:70` `:72` `:32` | advantage vô nghĩa, thưởng 0 im lặng |

## C.2. Luồng end-to-end — 6 lệnh

```bash
cd countdown-lab

# ① LUẬT CHẤM — phải xanh trước khi tin bất cứ số nào phía sau (~0.3 s, CPU)
.venv/Scripts/python.exe -m pytest tests -q

# ② ĐỀ + SPLIT + MANIFEST (seed cố định, từ chối ghi đè)
.venv/Scripts/python.exe -m src.generator --out data-v2 --count 400 --seed 100 \
    --method expression --profile id

# ③ MODEL GỐC = trần của inference-time scaling
.venv/Scripts/python.exe -m src.baseline --dataset data-v2/validation.jsonl \
    --out logs/v2-b3 --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
    --config-id v2-b3 --n 4 --style fewshot

# ④ DẠY KHUÔN (B4)  ~176 s, 1.23 GB
.venv/Scripts/python.exe -m src.sft.train --config configs/sft_lora_v2.yaml

# ⑤ RLVR (B5)  ~220 s
.venv/Scripts/python.exe -m src.grpo.train --config configs/grpo_v2_binary.yaml

# ⑥ ĐO — bắt buộc khai kế hoạch đã khóa (--expected-n không có default)
.venv/Scripts/python.exe -m src.eval --log logs/v2-b3.jsonl \
    --dataset data-v2/validation.jsonl --expected-n 4 --selection-budget 4 \
    --out logs/metrics-v2-b3.json
```

## C.3. Bốn cửa kiểm định tự động (không cần đọc code)

```bash
# Dataset còn đúng sha256 như manifest? (phát hiện sửa file sau khi đóng băng)
cd data-v2 && for f in train validation test-id; do
  a=$(sha256sum $f.jsonl | cut -d' ' -f1)
  b=$(grep -A3 "\"$f.jsonl\"" manifest-id.json | grep sha256 | cut -d'"' -f4)
  [ "$a" = "$b" ] && echo "OK  $f" || echo "LECH $f"; done; cd ..

# Từng reference có thật sự qua verifier?
.venv/Scripts/python.exe -c "from src.generator import read_jsonl,assert_dataset_valid as A; \
A(read_jsonl('data-v2/train.jsonl')+read_jsonl('data-v2/validation.jsonl')+read_jsonl('data-v2/test-id.jsonl')); print('hop le')"

# Invariant tự kiểm: B3 selected == pass@N của cùng pool
.venv/Scripts/python.exe -c "import json;m=json.load(open('logs/metrics-v2-b3.json'));print(m['selected_success_rate'])"

# Quét log nhiễm sleep TRƯỚC khi trích số chi phí
grep -o '\"seconds\": [0-9.]*' logs/<run>.jsonl | sort -t' ' -k2 -g | tail -3
```

## C.4. Ba bài học phương pháp (đều mua bằng thất bại thật)

1. **"Số liệu giống hệt" ≠ "model giống hệt."** Phản ứng đúng khi ba adapter cho cùng bảng metrics là **nghi pipeline**, rồi phân xử bằng 3 bước: hash trọng số → output thô → **tập hợp** đề giải được. Aggregate trùng nhau chỉ là trùng bộ đếm.
2. **Hai kết luận đã phải rút lại.** (a) "SFT giết đa dạng output" — bác bằng cách *đếm* số biểu thức khác nhau (SFT 4.00 > base 3.83); nguyên nhân thật là khuôn depth-2. (b) "Trần B3 = 0.083" — không tái lập ở 40 đề trên cả hai seed ⇒ đó là một câu ăn may trên 12 đề. *Kiểm định là đếm lại, không phải tin lần đo đầu.*
3. **Ba loại so sánh bị cấm:** khác ngân sách mẫu, khác dataset, khác chế độ giải mã; và không kết luận khi chênh lệch nhỏ hơn CI.

## C.5. Việc còn lại theo rubric của thầy

Đối chiếu `rl-reasoning-student-guide/05-nhiem-vu-va-ke-hoach/04-san-pham-va-tieu-chi-hoan-thanh.md` (đo ngày 2026-11-28): repo đã **đồng bộ tuyệt đối** (`HEAD == origin/main == 8691169`, 0/0, 289 file, file lớn nhất 12 KB), phần pipeline Gói C xong, còn **4 mục chưa đạt**:

| Rubric | Thiếu gì | Giá trị / chi phí |
|---|---|---|
| #5 + ô "phân tích lỗi" | **bảng phân tích 30–50 lỗi** (cổng tuần 11) | không cần GPU, dữ liệu đã có sẵn trong `logs/` — **khép 3 ô bằng 1 việc** |
| #10 adapter | chưa push — nhưng adapter chỉ **2.1 MB/file** ⇒ push hợp lệ | `.gitignore` chặn theo pattern `*.safetensors`, chưa đo lại từng trường hợp con |
| #5 test đối kháng | các họ tấn công chưa có test (schema, biên `seconds`, bỏ qua instruction) | CPU, thêm file test mới |
| ô "B4/B5" | notes đặt tên theo `config_id`, không dùng danh pháp B4/B5 | sửa docs, 15 phút |
| #11 demo tái lập | chưa ai clone sạch rồi chạy | phụ thuộc đồng nghiệp + quyền Collaborators |
| Tuần 12 báo cáo/slide | cố ý **chưa làm** | chờ thầy hướng dẫn chi tiết chủ nhật **2026-11-29** |
