from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Cụm cho thấy agent không trả lời được / không chắc chắn.
_UNCERTAIN = ("chưa có thông tin", "không biết", "chưa rõ", "không nhớ")
_CONCISE_WORD_LIMIT = 60


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) và kiểm tra các field tối thiểu."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of conversations")
    for conv in data:
        for key in ("id", "user_id", "turns", "recall_questions"):
            if key not in conv:
                raise ValueError(f"{path}: conversation missing '{key}'")
    return data


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (expected rỗng → 0).

    So khớp sau khi chuẩn hóa Unicode NFC + casefold.
    """

    if not expected:
        return 0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic chất lượng offline, thang 0–5 (KHÔNG phải đánh giá ngữ nghĩa của model):

    - Coverage (0–3): 3 × tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời.
    - Concise (0–1): 1 nếu câu trả lời không rỗng và ≤ 60 từ.
    - Confident (0–1): 1 nếu có ít nhất một chuỗi kỳ vọng và không chứa cụm bất định
      ("chưa có thông tin", "không biết", "chưa rõ", "không nhớ").
    """

    if not (answer or "").strip():
        return 0.0
    coverage = 3 * _hits(answer, expected) / len(expected) if expected else 0.0
    concise = 1.0 if len(answer.split()) <= _CONCISE_WORD_LIMIT else 0.0
    normalized = _norm(answer)
    confident = 1.0 if _hits(answer, expected) and not any(p in normalized for p in _UNCERTAIN) else 0.0
    return round(min(5.0, coverage + concise + confident), 2)


def _thread_id(conv_id: str, suffix: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(conv_id))
    return f"{safe}::{suffix}"


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ suite theo giao thức thống nhất.

    1. Nạp `turns` của mỗi conversation vào một training thread riêng.
    2. Ngay sau conversation đó, hỏi từng câu recall trong một thread MỚI riêng.
    3. Cộng token/prompt/compaction của mọi thread (training + recall).
    4. Memory growth = tổng kích thước profile của các user trong suite (sau − trước).
    Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ dùng trong hàm chấm.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        train_thread = _thread_id(conv["id"], "train")
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(conv["user_id"], train_thread, turn)

        for index, item in enumerate(conv["recall_questions"]):
            recall_thread = _thread_id(conv["id"], f"recall-{index}")
            threads.append(recall_thread)
            answer = agent.reply(conv["user_id"], recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|---|" + "---:|" * (len(COLUMNS) - 1),
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.2f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Mỗi agent dùng một thư mục state tạm mới; tự dọn khi xong."""

    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def _describe(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c["recall_questions"]) for c in conversations)
    return f"{len(conversations)} conversation, {turns} lượt, {recalls} câu recall"


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    suites = (
        ("Standard benchmark", root / "lab/raw-data/conversations.json"),
        ("Long-context stress benchmark", root / "lab/raw-data/advanced_long_context.json"),
    )
    print("# Day18 Track3 — Memory benchmark (offline)")
    print(
        f"Compact: threshold_tokens={config.compact_threshold_tokens}, "
        f"keep_messages={config.compact_keep_messages}. "
        "Token = ước lượng ceil(len/4), không phải hóa đơn API."
    )
    for title, path in suites:
        conversations = load_conversations(path)
        print(f"\n## {title} — {path.name} ({_describe(conversations)})\n")
        print(format_rows(run_suite(conversations, config)))


if __name__ == "__main__":
    main()
