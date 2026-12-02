# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Trần Quốc Tuấn
- MSSV: 2A202603561
- Link repo: https://github.com/trtuan475/K5-L3A-Track3-Day18-TranQuocTuan-2A202603561-MemorySystems4Agent
- Commit code đã chạy: [điền hash commit sau khi commit]
- Môi trường: Python 3.11.5, macOS 26.0, chạy offline hoàn toàn (không API key).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                    # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q  # 27 passed
python lab/tools/test_lab.py lab/tests/student -q     # 4 passed
python lab/src/benchmark.py
```

Log: [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt), [`pytest-student.txt`](../../lab/results/pytest-student.txt), [`benchmark.txt`](../../lab/results/benchmark.txt).

## Thiết kế CP1–CP3

**Ba lớp memory**

| Lớp | Nơi lưu | Baseline | Advanced |
|---|---|---|---|
| Short-term | message của thread (RAM) | toàn bộ lịch sử | chỉ `keep_messages` message gần nhất |
| Persistent | `state/profiles/<user_id>/User.md` | không có | có, đọc lại sau khi tạo instance mới |
| Compact | summary theo thread (RAM) | không có | phần lịch sử cũ được nén khi vượt ngưỡng |

**Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng → 0. Một hàm duy nhất dùng cho cả hai agent, compact và benchmark.

**Hồ sơ `User.md`** (`UserProfileStore`): mỗi fact một dòng `- Nhãn (key): giá trị`, ví dụ `- Nơi ở hiện tại (location): Huế`. File vẫn là markdown đọc được bằng mắt, đồng thời parse lại được thành dict (`facts()`). `upsert_facts()` gộp fact: field thường thì giá trị mới ghi đè (correction), `interests` thì hợp tập. Nếu không có gì thay đổi thì không ghi file. Các dòng ghi chú tự do khác trong file được giữ nguyên.

**Bảo vệ đường dẫn** (`path_for`): `user_id` phải khớp `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$` và không chứa `..`, ngoài ra kiểm tra lại `resolve().is_relative_to(root)`. ID không hợp lệ bị từ chối bằng `ValueError`. Mình chọn từ chối thay vì slugify vì slugify có thể khiến hai user khác nhau (`a.b` và `a_b`) dùng chung một file.

**Trích fact** (`extract_profile_updates`): xử lý theo từng câu.
1. Bỏ câu hỏi: câu kết thúc bằng `?` hoặc chứa "là gì", "ở đâu", "phải không"…
2. Địa danh (lấy từ `find_known_locations`) và nghề (cụm kết thúc bằng engineer, manager, scientist…) chỉ được nhận khi mệnh đề ngay trước nó kết thúc bằng động từ khẳng định ("ở", "sống ở", "làm", "sang", "là", "nghề").
3. Loại các giá trị bị phủ định hoặc là nhiễu: nếu mệnh đề phía trước (tách theo `,` `;` `:` "nhưng" "chứ" "dù") chứa "không", "không còn", "lúc đầu", "trước đó", "đùa", "nếu", "đừng"…, hoặc ngay sau giá trị là "chỉ là" / "không phải".
4. Trong một tin nhắn có nhiều ứng viên thì lấy ứng viên khẳng định cuối cùng.

Ví dụ: "giờ mình đang ở Huế **chứ không còn ở** Đà Nẵng" → chỉ nhận Huế. "Hà Nội **chỉ là** nơi đi họp" → không nhận gì. "mình đùa … **hay là chuyển sang** product manager" → không nhận gì.

Style trả lời được chuẩn hóa thành từ khóa ("ngắn gọn", "3 bullet", "có ví dụ thực chiến", "nhấn trade-off"). Tên, đồ uống, món ăn, thú cưng dùng regex theo mẫu câu khẳng định.

**Compact** (`CompactMemoryManager`): sau mỗi `append`, nếu `token(summary) + token(messages) > threshold_tokens` và số message lớn hơn `keep_messages` thì toàn bộ message trừ `keep_messages` message cuối được nén. Summary gồm hai phần:
- **Fact**: trích từ lời user trong phần bị nén và gộp với fact của summary trước bằng `merge_facts`, nên fact cũ không bị mất qua nhiều lần nén và correction vẫn đúng.
- **Ý chính gần nhất**: tối đa 6 dòng, mỗi dòng là câu khẳng định đầu tiên của một message, cắt còn 12 từ.

Nhờ vậy độ dài summary bị chặn trên thay vì tăng theo lịch sử. Counter compaction tính theo thread và chỉ tăng khi thật sự có phần cũ bị nén. Ngưỡng là ngưỡng kích hoạt, không phải trần cứng: một message đơn lẻ dài hơn ngưỡng vẫn được giữ nguyên.

**Advanced agent** (`AdvancedAgent._reply_offline`): làm đúng thứ tự trích fact → `upsert_facts` → append user → đo prompt (`User.md` + summary + recent, message hiện tại tính đúng một lần) → sinh câu trả lời → append assistant → cộng counter. Compact memory được khóa theo `user_id/thread_id`, nên hai user dùng cùng tên thread không lẫn lịch sử. Các counter công khai vẫn tra theo `thread_id` đúng interface.

**Sinh câu trả lời offline** (`answer_from_facts`, dùng chung cho hai agent): nhận diện các field được hỏi qua từ khóa ("tên", "ở đâu", "nghề", "style", "đồ uống"…) và chỉ trả về giá trị hiện hành. Hai agent chỉ khác nhau ở **nguồn fact**: Baseline trích lại từ lịch sử của chính thread, Advanced đọc `User.md`. Như vậy chênh lệch trong benchmark đến từ kiến trúc memory chứ không đến từ cách viết câu trả lời. Advanced không lấy fact từ summary để trả lời, vì `User.md` đã là nguồn chuẩn và đã áp dụng correction.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Cấu hình mặc định `threshold_tokens=600`, `keep_messages=4`.

**Standard** — `conversations.json` (10 conversation, 101 lượt, 14 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2606 | 11577 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2743 | 22210 | 1.00 | 5.00 | 478 | 0 |

**Long-context stress** — `advanced_long_context.json` (1 conversation, 16 lượt, 3 câu recall)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2717 | 22128 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2757 | 8978 | 1.00 | 5.00 | 331 | 10 |

**Định nghĩa các chỉ số**
- *Agent tokens only*: tổng `estimate_tokens(user) + estimate_tokens(response)` của mọi lượt, gồm cả lượt recall.
- *Prompt tokens processed*: tổng context thật của mỗi lượt. Baseline: toàn bộ lịch sử thread cộng message hiện tại. Advanced: `User.md` + summary + recent messages. Không có system prompt.
- *Cross-session recall*: chuẩn hóa NFC + `casefold()` rồi so khớp chuỗi con. Đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0, expected rỗng = 0. Lấy trung bình trên các câu recall.
- *Response quality* (heuristic, thang 0–5, **không phải đánh giá ngữ nghĩa của model**):
  `quality = 3 × (số chuỗi kỳ vọng xuất hiện / số chuỗi kỳ vọng) + 1[không rỗng và ≤ 60 từ] + 1[trúng ≥ 1 chuỗi kỳ vọng và không chứa "chưa có thông tin" / "không biết" / "chưa rõ" / "không nhớ"]`. Baseline được 1.00 chỉ nhờ điểm ngắn gọn.
- *Memory growth*: tổng kích thước `User.md` của các user trong suite, đo lúc kết thúc trừ lúc bắt đầu. Baseline = 0.
- *Compactions*: tổng trên mọi thread của suite, gồm cả thread recall.

**Giao thức**
- Mỗi conversation dùng một training thread `<id>::train`. Ngay sau đó, mỗi câu recall dùng một thread mới `<id>::recall-<i>`.
- Hồ sơ được giữ qua các conversation trong cùng suite.
- Mỗi agent trong mỗi suite chạy với một `TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=...)`), tự dọn khi xong.
- Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ được hàm chấm dùng.
- Mình chạy benchmark hai lần và so bằng `diff`: kết quả giống hệt nhau.

## Phân tích và test CP5

**Recall qua instance mới.** Fact được ghi vào `User.md` trên đĩa ngay trong lượt hội thoại. Một `AdvancedAgent` mới chỉ cần đọc lại file nên trả lời được trong thread mới. Baseline đạt recall 0 ở cả hai bảng vì mỗi câu recall được hỏi trong một thread trống, và Baseline cố ý không dùng `user_id` để tra nhớ.

**Correction.** Ở bộ Standard, câu trả lời của Advanced có Huế (không có Đà Nẵng) và MLOps engineer (không có backend engineer). Ở bộ Stress, nơi ở chuyển từ Huế sang Đà Nẵng, còn Hà Nội và product manager bị bỏ qua. Lưu ý recall dạng so khớp chuỗi sẽ vẫn cho 1 điểm nếu câu trả lời liệt kê cả giá trị cũ lẫn mới. Vì vậy test cá nhân kiểm tra thêm rằng giá trị cũ **không** xuất hiện.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 22.210 so với 11.577, gấp khoảng 1,9 lần).** Mỗi conversation chỉ khoảng 10 lượt ngắn nên không thread nào vượt ngưỡng 600 token (0 compaction). Lợi ích của compact chưa xuất hiện, trong khi lượt nào Advanced cũng nạp thêm `User.md` (khoảng 100 token ở cuối suite: 478 byte ≈ 102 token). Ngoài ra các thread recall của Baseline gần như trống, còn thread recall của Advanced vẫn mang hồ sơ. Đây là cái giá của persistent memory: đổi token lấy recall (0 → 1).

**Compact ở thread dài (Stress: 8.978 so với 22.128, khoảng 41%).** Prompt của Baseline tăng gần như bậc hai vì mỗi lượt lặp lại toàn bộ lịch sử. Advanced nén 10 lần, nên prompt mỗi lượt bị chặn ở mức khoảng `User.md` + summary (tối đa 6 ý) + 4 message gần nhất. *Agent tokens only* của hai agent gần bằng nhau (2.717 và 2.757) vì chỉ số này không tính phần lịch sử lặp lại. Advanced cao hơn một chút do câu trả lời liệt kê fact.

**Memory growth.** `User.md` tăng 478 byte (Standard) và 331 byte (Stress). File chỉ tăng khi có field mới. Correction ghi đè chứ không nối thêm, nên kích thước gần như ổn định. Riêng `interests` là field hợp tập nên có thể dài dần theo thời gian (hiện là "AI ứng dụng, Python, AI agent, benchmark memory"). Toàn bộ hồ sơ được nạp vào prompt mỗi lượt, nên mỗi byte tăng thêm là chi phí lặp lại ở mọi lượt sau.

**Giới hạn của heuristic và mô phỏng offline**
- Trích fact bằng regex và danh sách từ khóa. Nó bỏ sót cách nói khác (ví dụ "nhà mình giờ ở Huế"), địa danh ngoài `KNOWN_LOCATIONS` và nghề không kết thúc bằng engineer/manager/…
- Style trả lời lấy theo câu mới nhất. Một câu chỉ nói "gọn" sẽ làm mất "3 bullet" đã lưu trước đó. Dataset không bị ảnh hưởng vì "3 bullet" được nhắc lại ở cuối, nhưng đây là rủi ro thật.
- Phần "ý chính" của summary là câu đầu cắt 12 từ, nên mất sắc thái (ví dụ các pattern readiness/externality của bộ Stress). Fact có cấu trúc được giữ, còn nội dung tự do thì không.
- Câu trả lời offline chỉ liệt kê fact, không phải câu văn tự nhiên. Quality 5.00 phản ánh công thức heuristic, không phải chất lượng hội thoại thật.
- Token là ước lượng `len/4`, không phải tokenizer của provider và không phải hóa đơn API. Tiếng Việt có dấu thường tốn nhiều token hơn ước lượng này.

**Bốn test cá nhân** ([`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py)) dùng dữ liệu ngoài dataset (Thu Trang, Cần Thơ → Hải Phòng, data scientist, Đà Lạt là nơi đi họp, Minh Khoa ở Vinh):
1. `test_user_markdown_read_write_edit`: đọc khi chưa có file; upsert rồi đọc lại bằng store mới; correction không còn giá trị cũ; hợp tập `interests`; upsert không thay đổi gì thì không ghi; `edit_text` chỉ thay một lần và trả False khi không thấy chuỗi; tách biệt user; từ chối 5 kiểu ID có thể thoát thư mục.
2. `test_compact_trigger`: thread ngắn không bị nén; thread dài nén ≥ 2 lần; giữ chính xác 2 message gần nhất; summary vẫn chứa tên và nơi ở từ message đầu tiên; summary ngắn hơn 1/3 phần lịch sử bị thay; counter tách theo thread.
3. `test_cross_session_recall`: Advanced sau khi tạo instance mới, ở thread mới, trả lời đúng tên, nơi ở mới và nghề, đồng thời **không** chứa Cần Thơ, Đà Lạt, product manager hay dữ liệu của user khác. Baseline nhớ trong cùng thread, quên ở thread mới và không tạo `User.md`.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài; Advanced có compaction và prompt nhỏ hơn một nửa Baseline; prompt mỗi lượt của Advanced không tăng theo lịch sử; sau khi nén vẫn nhớ fact ban đầu ở thread mới.

**Kiểm chứng rằng test bắt được hành vi sai.** Mình gài từng lỗi vào code (monkeypatch) và chạy lại test: summary làm mất fact cũ (cả 4 test fail); bỏ qua correction (test 1 và 3 fail); compact chỉ cắt bỏ lịch sử, không có summary (test 2 fail); không lọc phủ định/nhiễu (test 3 fail); chỉ nhớ trên RAM, không đọc `User.md` (test 3 fail). Mọi lỗi gài vào đều bị ít nhất một test bắt.

**Lỗi đã tìm được và cách sửa.** Khi chạy `extract_profile_updates` trên toàn bộ dataset (không chỉ test cố định), mình thấy hai lỗi:
- Nghề bị trích thành `"m backend engineer"`. Lookbehind `(?<![A-Za-z0-9])` không chặn ký tự "à" có dấu, nên chữ "m" cuối của "làm" lọt vào kết quả. Sửa thành `(?<![\w-])` (Unicode).
- "giờ chuyển sang MLOps engineer" không trích được gì. Regex nuốt cả từ "sang" vào cụm nghề nên phần trước không còn từ khóa kích hoạt. Sửa bằng cách bỏ dần từ đầu cụm cho tới khi phần đứng trước là ngữ cảnh khẳng định.

Kiểm lại: chạy lại trên dataset, nghề chuyển đúng từ backend engineer sang MLOps engineer ở conv-06, và test CP1–CP3 vẫn pass.

## Bonus và tự đánh giá

Không thực hiện bonus (B1 confidence threshold, B2 memory decay, B3 live mode). Live mode vẫn để `NotImplementedError` trong `_maybe_build_langchain_agent`.

Tự đánh giá phần bắt buộc: C1–C9 có đủ bằng chứng (test cố định 27/27, test cá nhân 4/4, benchmark lặp lại được). Phần C10 tùy TA đánh giá báo cáo. Điểm còn yếu là trích fact dạng heuristic như đã nêu ở phần giới hạn. Bonus: 0/10.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** dùng Claude Code (Anthropic) để hỗ trợ viết code CP1–CP4, test cá nhân và bản nháp báo cáo. Mình tự kiểm chứng bằng cách chạy test cố định, chạy trích fact trên toàn bộ dataset, gài lỗi để kiểm tra test cá nhân, và chạy benchmark hai lần để so sánh.
- **Tài liệu:** `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `lab/src/vi_text.py` của đề bài.
- **Khó khăn:** phân biệt fact hiện tại với correction và nhiễu trong tiếng Việt chỉ bằng heuristic. Cách giải quyết là xét theo mệnh đề (tách bằng dấu câu và "chứ", "nhưng", "dù"), yêu cầu động từ khẳng định đứng ngay trước giá trị, và loại mệnh đề có dấu hiệu phủ định. Khó khăn thứ hai là giữ summary ngắn mà không mất fact qua nhiều lần nén; mình tách summary thành phần fact có cấu trúc (gộp được) và phần ý chính có giới hạn số dòng.
