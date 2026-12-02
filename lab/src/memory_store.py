from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng tập hợp: giá trị mới được hợp (union) với giá trị cũ thay vì ghi đè.
LIST_FIELDS = {"interests"}

PROFILE_HEADER = "# User Profile"


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự / token sau khi bỏ khoảng trắng đầu cuối.

    Dùng chung cho Baseline, Advanced, compact và benchmark để mọi phép đo cùng thang.
    Đây không phải tokenizer thật của provider nào; chỉ ổn định và xác định.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Profile facts helpers (parse / render / merge)
# ---------------------------------------------------------------------------

_FACT_LINE = re.compile(r"^- [^\n(]*\((?P<key>[a-z_]+)\): (?P<value>.*)$")


def parse_profile_facts(content: str) -> dict[str, str]:
    """Đọc các dòng `- Nhãn (key): value` trong User.md thành dict."""

    facts: dict[str, str] = {}
    for line in (content or "").splitlines():
        match = _FACT_LINE.match(line.strip())
        if match:
            facts[match.group("key")] = match.group("value").strip()
    return facts


def merge_facts(old: dict[str, str], new: dict[str, str]) -> dict[str, str]:
    """Fact mới thay fact cũ (correction); field dạng list thì hợp lại, giữ thứ tự."""

    merged = dict(old)
    for key, value in new.items():
        value = value.strip()
        if not value:
            continue
        if key in LIST_FIELDS and merged.get(key):
            items = [x.strip() for x in merged[key].split(",") if x.strip()]
            seen = {x.casefold() for x in items}
            for item in (x.strip() for x in value.split(",")):
                if item and item.casefold() not in seen:
                    items.append(item)
                    seen.add(item.casefold())
            merged[key] = ", ".join(items)
        else:
            merged[key] = value
    return merged


def _ordered_keys(facts: dict[str, str]) -> list[str]:
    known = [k for k in PROFILE_FIELDS if k in facts]
    extra = sorted(k for k in facts if k not in PROFILE_FIELDS)
    return known + extra


def render_facts(facts: dict[str, str]) -> list[str]:
    return [f"- {PROFILE_FIELDS.get(k, k)} ({k}): {facts[k]}" for k in _ordered_keys(facts)]


# ---------------------------------------------------------------------------
# Persistent profile store
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass
class UserProfileStore:
    """Lưu `User.md` bền vững: mỗi user một file `root_dir/<user_id>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        # Không slugify (tránh hai user khác nhau trùng file); ID không an toàn bị từ chối.
        if not isinstance(user_id, str) or not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        root = self.root_dir.resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"User path escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để không bị đổi newline theo hệ điều hành; file_size khớp len(utf-8).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helpers cho Advanced agent -------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Gộp fact mới vào User.md. Giữ nguyên các dòng ghi chú tự do khác. Trả về True nếu file đổi."""

        if not updates:
            return False
        content = self.read_text(user_id)
        old = parse_profile_facts(content)
        merged = merge_facts(old, updates)
        if merged == old:
            return False
        other_lines = [
            line
            for line in content.splitlines()
            if line.strip() and line.strip() != PROFILE_HEADER and not _FACT_LINE.match(line.strip())
        ]
        lines = [PROFILE_HEADER, "", *render_facts(merged)]
        if other_lines:
            lines += ["", *other_lines]
        self.write_text(user_id, "\n".join(lines) + "\n")
        return True


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, offline)
# ---------------------------------------------------------------------------

_QUESTION_HINTS = re.compile(
    r"(là gì|tên gì|ở đâu|làm gì|nghề gì|con gì|phải không|hay không|có biết|được không)",
    re.IGNORECASE,
)
# Mệnh đề chứa các dấu hiệu này → địa danh/nghề phía sau không phải fact hiện tại.
_NEGATION = re.compile(
    r"(không|chưa|đừng|chẳng|lúc đầu|trước đó|trước đây|từng|đùa|giả sử|hay là|nếu|thay vì)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\bnhưng\b|\bchứ\b|\bdù\b|\bthay vì\b", re.IGNORECASE)
_LOCATION_TRIGGER = re.compile(
    r"(?:\bở|sống tại|làm việc tại|\bsang|nơi ở(?: hiện tại)? là)\s*$", re.IGNORECASE
)
_PROFESSION = re.compile(
    r"(?<![\w-])((?:[A-Za-z][A-Za-z0-9/+-]*\s+){0,2}?"
    r"(?:engineer|manager|developer|scientist|designer|analyst|researcher|architect))\b",
    re.IGNORECASE,
)
_PROFESSION_TRIGGER = re.compile(r"(?:\blàm|\blà|\bsang|\bnghề|\bthành)\s*$", re.IGNORECASE)
_NOISE_AFTER = re.compile(r"^\s*(?:chỉ là|không phải)", re.IGNORECASE)
_NAME = re.compile(
    r"(?:\b(?:mình|tôi|em)\s+tên\s+là|\btên\s+(?:của\s+)?(?:mình|tôi|em)\s+là)\s+",
    re.IGNORECASE,
)
_DRINK = re.compile(
    r"đồ uống (?:yêu thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? là\s+([^,.;!?]+)", re.IGNORECASE
)
_DRINK_HABIT = re.compile(
    r"\b(?:mình|tôi)\s+(?:vẫn\s+|hay\s+|thường\s+)?uống\s+(.+?)(?=\s+(?:như cũ|mỗi ngày|nhưng|và|vì)\b|[,.;!?]|$)",
    re.IGNORECASE,
)
_FOOD = re.compile(
    r"món (?:ăn )?(?:yêu thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? là\s+([^,.;!?]+)", re.IGNORECASE
)
_PET = re.compile(r"\bnuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^,.;!?]+)", re.IGNORECASE)
_INTEREST_TRIGGER = re.compile(r"\b(?:thích|quan tâm)\b", re.IGNORECASE)
_INTEREST_TERMS = (
    "AI ứng dụng", "AI agent", "MLOps", "Python", "RAG", "evaluation",
    "memory architecture", "benchmark memory", "AI",
)
_STYLE_TRIGGER = re.compile(r"(trả lời|style|giải thích)", re.IGNORECASE)
_STYLE_CORE = re.compile(r"(ngắn|gọn|bullet)", re.IGNORECASE)


def _is_question(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or bool(_QUESTION_HINTS.search(sentence))


def _clause_before(sentence: str, index: int) -> str:
    return _CLAUSE_SPLIT.split(sentence[:index])[-1]


def _affirmed(sentence: str, start: int, end: int, trigger: re.Pattern[str]) -> bool:
    """Giá trị ở [start:end) là fact khẳng định khi đứng sau động từ trigger, không bị phủ định."""

    clause = _clause_before(sentence, start)
    if not trigger.search(clause) or _NEGATION.search(clause):
        return False
    return not _NOISE_AFTER.match(sentence[end:])


def _extract_name(sentence: str) -> str | None:
    match = _NAME.search(sentence)
    if not match:
        return None
    words: list[str] = []
    for token in sentence[match.end():].split():
        word = token.rstrip(",.;:!?")
        if not word or not word[0].isupper():
            break
        words.append(word)
        if word != token:  # token kết thúc bằng dấu câu
            break
    return " ".join(words) or None


def _extract_location(sentence: str) -> str | None:
    found = None
    for name, _ in find_known_locations(sentence):
        for match in re.finditer(re.escape(name), sentence, re.IGNORECASE):
            if _affirmed(sentence, match.start(), match.end(), _LOCATION_TRIGGER):
                if found is None or match.start() >= found[0]:
                    found = (match.start(), name)
    return found[1] if found else None


def _extract_profession(sentence: str) -> str | None:
    found = None
    for match in _PROFESSION.finditer(sentence):
        # Cụm khớp có thể nuốt cả từ tiếng Việt không dấu ("sang MLOps engineer"):
        # bỏ dần từ đầu cụm cho tới khi phần đứng trước là ngữ cảnh khẳng định.
        start = match.start(1)
        for word in re.finditer(r"\S+", match.group(1)):
            if _affirmed(sentence, start + word.start(), match.end(1), _PROFESSION_TRIGGER):
                found = sentence[start + word.start():match.end(1)].strip()
                break
    return found


def _extract_style(sentence: str) -> str | None:
    if not (_STYLE_TRIGGER.search(sentence) and _STYLE_CORE.search(sentence)):
        return None
    lower = sentence.casefold()
    parts = []
    if "ngắn" in lower or "gọn" in lower:
        parts.append("ngắn gọn")
    count = re.search(r"(\d+)\s*bullet", lower)
    if count:
        parts.append(f"{count.group(1)} bullet")
    elif "bullet" in lower:
        parts.append("dạng bullet")
    if "ví dụ thực chiến" in lower:
        parts.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in lower:
        parts.append("có ví dụ thực tế")
    elif "ví dụ" in lower:
        parts.append("có ví dụ")
    if "cấu trúc" in lower:
        parts.append("có cấu trúc")
    if "rõ ý" in lower:
        parts.append("rõ ý")
    if "trade-off" in lower:
        parts.append("nhấn trade-off")
    return ", ".join(parts) or None


def _extract_interests(sentence: str) -> str | None:
    if not _INTEREST_TRIGGER.search(sentence):
        return None
    found: list[str] = []
    remaining = sentence
    for term in _INTEREST_TERMS:  # cụm dài trước, xóa khỏi câu để "AI" không trùng "AI ứng dụng"
        pattern = re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])")
        if pattern.search(remaining):
            found.append(term)
            remaining = pattern.sub(" ", remaining)
    return ", ".join(found) or None


def _first(pattern: re.Pattern[str], sentence: str) -> str | None:
    match = pattern.search(sentence)
    if not match:
        return None
    if _NEGATION.search(_clause_before(sentence, match.start())):
        return None
    value = re.sub(r"\s+(?:nhé|nha|ạ)$", "", match.group(1).strip(), flags=re.IGNORECASE)
    return value or None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích fact ổn định từ một tin nhắn của user → dict field → giá trị.

    - Bỏ qua câu hỏi (kết thúc bằng `?` hoặc chứa "là gì", "ở đâu", "phải không", ...).
    - Địa danh/nghề chỉ được nhận khi đứng sau động từ khẳng định ("ở", "sống ở", "làm",
      "sang", "là") và mệnh đề đó không chứa phủ định/nhiễu ("không còn", "lúc đầu",
      "đùa", "nếu", ...). Nhiều ứng viên trong cùng tin nhắn → lấy ứng viên khẳng định sau cùng.
    - Style trả lời được chuẩn hóa thành các từ khóa ("ngắn gọn", "3 bullet", ...).
    """

    extractors = {
        "name": _extract_name,
        "location": _extract_location,
        "profession": _extract_profession,
        "response_style": _extract_style,
        "interests": _extract_interests,
        "favorite_drink": lambda s: _first(_DRINK, s) or _first(_DRINK_HABIT, s),
        "favorite_food": lambda s: _first(_FOOD, s),
        "pet": lambda s: _first(_PET, s),
    }
    updates: dict[str, str] = {}
    for sentence in split_sentences(normalize_text(message)):
        if _is_question(sentence):
            continue
        for key, extractor in extractors.items():
            value = extractor(sentence)
            if value:
                updates = merge_facts(updates, {key: value})
    return updates


# ---------------------------------------------------------------------------
# Summary + compact memory
# ---------------------------------------------------------------------------

_NOTE_WORDS = 12


def _note_for(message: dict[str, str]) -> str | None:
    """Ý chính ngắn của một message: câu khẳng định đầu tiên, cắt còn ~12 từ."""

    sentences = split_sentences(message.get("content", ""))
    if not sentences:
        return None
    chosen = next((s for s in sentences if not _is_question(s)), sentences[0])
    words = chosen.split()
    text = " ".join(words[:_NOTE_WORDS]) + (" …" if len(words) > _NOTE_WORDS else "")
    return f"{message.get('role', 'user')}: {text}"


def _digest(messages: list[dict[str, str]]) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        if message.get("role") == "user":
            # Chỉ trích fact/ý chính từ lời user; câu trả lời của agent có thể lặp lại thông tin cũ.
            facts = merge_facts(facts, extract_profile_updates(message.get("content", "")))
            note = _note_for(message)
            if note:
                notes.append(note)
    return facts, notes


def _render_summary(facts: dict[str, str], notes: list[str], compacted: int, max_items: int) -> str:
    lines = [f"[Tóm tắt {compacted} tin nhắn cũ đã nén]"]
    if facts:
        lines.append("Fact: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {facts[k]}" for k in _ordered_keys(facts)))
    kept = notes[-max_items:] if max_items > 0 else []
    if kept:
        lines.append("Ý chính gần nhất:")
        lines += [f"- {note}" for note in kept]
    return "\n".join(lines)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định trích từ lời user + tối đa `max_items` ý chính gần nhất."""

    facts, notes = _digest(messages)
    return _render_summary(facts, notes, len(messages), max_items)


@dataclass
class CompactMemoryManager:
    """Compact memory theo thread.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens` và có phần cũ để nén,
      chuyển phần cũ vào summary. Summary kế thừa fact/ý chính của summary trước
      (fact mới ghi đè fact cũ), số ý chính bị giới hạn nên summary không phình theo lịch sử.
    - Đếm số lần compact theo thread.
    """

    threshold_tokens: int
    keep_messages: int
    max_summary_items: int = 6
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "facts": {},
                "notes": [],
                "compacted_messages": 0,
            }
        return self.state[thread_id]

    @staticmethod
    def _tokens(thread: dict[str, object]) -> int:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self._tokens(thread) > self.threshold_tokens and len(messages) > keep:
            self._compact(thread, keep)

    def _compact(self, thread: dict[str, object], keep: int) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        split = len(messages) - keep
        old, recent = messages[:split], messages[split:]
        facts, notes = _digest(old)
        thread["facts"] = merge_facts(thread["facts"], facts)  # type: ignore[arg-type]
        thread["notes"] = (list(thread["notes"]) + notes)[-self.max_summary_items:]  # type: ignore[call-overload]
        thread["compacted_messages"] = int(thread["compacted_messages"]) + len(old)  # type: ignore[call-overload]
        thread["summary"] = _render_summary(
            thread["facts"],  # type: ignore[arg-type]
            thread["notes"],  # type: ignore[arg-type]
            thread["compacted_messages"],  # type: ignore[arg-type]
            self.max_summary_items,
        )
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[call-overload]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[call-overload]
        }

    def context_tokens(self, thread_id: str) -> int:
        """Token của summary + messages hiện có trong thread (cùng estimator)."""

        thread = self.state.get(thread_id)
        return self._tokens(thread) if thread else 0

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[call-overload]


# ---------------------------------------------------------------------------
# Offline responder dùng chung cho Baseline và Advanced
# ---------------------------------------------------------------------------
# Hai agent chỉ khác nhau ở *nguồn fact* (lịch sử trong thread vs User.md + summary),
# còn cách sinh câu trả lời offline là một — để benchmark so sánh công bằng.

_RECALL_HINTS = re.compile(r"(nhắc lại|tóm tắt|nhớ lại|là ai)", re.IGNORECASE)
_FIELD_HINTS: dict[str, re.Pattern[str]] = {
    "name": re.compile(r"(\btên\b|là ai)", re.IGNORECASE),
    "location": re.compile(r"(ở đâu|nơi ở|đang ở|còn ở|sống|\bở\b)", re.IGNORECASE),
    "profession": re.compile(r"(nghề|làm gì|công việc)", re.IGNORECASE),
    "response_style": re.compile(r"(style|kiểu trả lời|trả lời)", re.IGNORECASE),
    "interests": re.compile(r"(quan tâm|là ai|sở thích kỹ thuật)", re.IGNORECASE),
    "favorite_drink": re.compile(r"(đồ uống|uống)", re.IGNORECASE),
    "favorite_food": re.compile(r"(món ăn|\băn\b)", re.IGNORECASE),
    "pet": re.compile(r"(nuôi|thú cưng|con gì)", re.IGNORECASE),
}


def is_recall_request(message: str) -> bool:
    """Tin nhắn hỏi/yêu cầu nhắc lại thông tin (kể cả câu mệnh lệnh không có dấu `?`)."""

    text = normalize_text(message)
    return any(_is_question(s) for s in split_sentences(text)) or bool(_RECALL_HINTS.search(text))


def requested_fields(message: str) -> list[str]:
    text = normalize_text(message)
    fields = [key for key, pattern in _FIELD_HINTS.items() if pattern.search(text)]
    if not fields and _RECALL_HINTS.search(text):
        fields = list(PROFILE_FIELDS)  # "tóm tắt về mình" → toàn bộ hồ sơ
    return fields


def answer_from_facts(message: str, facts: dict[str, str]) -> str:
    """Sinh câu trả lời offline, xác định, chỉ dựa trên `facts` hiện hành (không lặp fact cũ)."""

    if not is_recall_request(message):
        learned = extract_profile_updates(message)
        if learned:
            noted = "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in learned.items())
            return f"Đã ghi nhận — {noted}."
        return "Đã ghi nhận."
    fields = requested_fields(message)
    if not fields:
        return "Mình chưa rõ bạn muốn nhắc lại thông tin nào."
    known = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in fields if facts.get(k)]
    missing = [PROFILE_FIELDS[k].lower() for k in fields if not facts.get(k)]
    parts = []
    if known:
        parts.append("Theo những gì mình nhớ — " + "; ".join(known) + ".")
    if missing:
        parts.append("Mình chưa có thông tin về " + ", ".join(missing) + ".")
    return " ".join(parts)
