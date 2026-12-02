from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact thấp để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    # Chưa có file → chuỗi rỗng, size 0, không tạo file khi chỉ đọc.
    assert store.read_text("thu_trang") == ""
    assert store.file_size("thu_trang") == 0
    assert not store.path_for("thu_trang").exists()

    # Ghi qua upsert → file markdown đọc lại được, kể cả từ instance store mới.
    assert store.upsert_facts("thu_trang", {"name": "Thu Trang", "location": "Cần Thơ"}) is True
    reopened = UserProfileStore(tmp_path / "profiles")
    assert reopened.facts("thu_trang") == {"name": "Thu Trang", "location": "Cần Thơ"}
    assert "Cần Thơ" in reopened.read_text("thu_trang")

    # Correction: giá trị mới thay giá trị cũ, không còn giá trị cũ trong file.
    store.upsert_facts("thu_trang", {"location": "Hải Phòng"})
    content = store.read_text("thu_trang")
    assert "Hải Phòng" in content and "Cần Thơ" not in content

    # interests là field dạng tập hợp: hợp lại, không trùng.
    store.upsert_facts("thu_trang", {"interests": "Python, RAG"})
    store.upsert_facts("thu_trang", {"interests": "rag, MLOps"})
    assert store.facts("thu_trang")["interests"] == "Python, RAG, MLOps"

    # Upsert không đổi gì → không ghi lại file.
    size = store.file_size("thu_trang")
    assert store.upsert_facts("thu_trang", {"location": "Hải Phòng"}) is False
    assert store.file_size("thu_trang") == size == len(store.read_text("thu_trang").encode("utf-8"))

    # edit_text: thay đúng một lần; không thấy → False, nội dung giữ nguyên.
    store.write_text("other", "Huế, Huế")
    assert store.edit_text("other", "Huế", "Vinh") is True
    assert store.read_text("other") == "Vinh, Huế"
    assert store.edit_text("other", "Đà Lạt", "x") is False
    assert store.read_text("other") == "Vinh, Huế"
    assert store.facts("thu_trang")["location"] == "Hải Phòng"  # user khác không bị ảnh hưởng

    # ID có thể thoát thư mục profile bị từ chối.
    for bad in ("../escape", "a/../../b", "..", "/etc/passwd", ""):
        with pytest.raises(ValueError):
            store.path_for(bad)


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=120, keep_messages=2)

    # Thread ngắn dưới ngưỡng → không compact, giữ nguyên message.
    manager.append("short", "user", "Xin chào")
    manager.append("short", "assistant", "Chào bạn")
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["summary"] == ""
    assert len(manager.context("short")["messages"]) == 2

    # Thread dài: fact ở message đầu, sau đó nhiều message dài.
    manager.append("long", "user", "Mình tên là Thu Trang. Mình đang sống ở Cần Thơ.")
    filler = [f"Ghi chú pipeline số {i}: " + "dữ liệu huấn luyện và đánh giá mô hình. " * 8 for i in range(12)]
    for text in filler:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    replaced = ["Mình tên là Thu Trang. Mình đang sống ở Cần Thơ."] + filler[:-2]
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    # Giữ chính xác 2 message gần nhất.
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    # Summary vẫn giữ fact từ message đầu tiên qua nhiều lần compact...
    assert "thu trang" in norm(ctx["summary"]) and "cần thơ" in norm(ctx["summary"])
    # ...và thực sự ngắn hơn phần lịch sử bị thay thế (không chỉ nối chuỗi).
    assert estimate_tokens(ctx["summary"]) < sum(estimate_tokens(t) for t in replaced) / 3
    # Thread khác không dùng chung counter/message.
    assert manager.compaction_count("short") == 0
    assert manager.compaction_count("unseen") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    learn = [
        "Mình tên là Thu Trang. Mình đang sống ở Cần Thơ và làm data scientist.",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Hải Phòng.",
        "Đà Lạt chỉ là nơi đi họp tuần trước, mình không sống ở đó.",
        "Có lúc mình đùa là chuyển sang product manager, nhưng đó chỉ là câu đùa.",
        "Mình có sống ở Cần Thơ không?",
    ]
    for message in learn:
        advanced.reply("thu_trang", "learn", message)
        baseline.reply("thu_trang", "learn", message)
    advanced.reply("khoa", "learn", "Mình tên là Minh Khoa. Mình ở Vinh và làm backend engineer.")

    question = "Nhắc lại tên, nơi ở hiện tại và nghề nghiệp của mình."

    # Advanced: instance mới + thread mới vẫn nhớ, đúng bản correction, không lẫn user khác.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("thu_trang", "fresh", question)["response"])
    assert "thu trang" in answer and "hải phòng" in answer and "data scientist" in answer
    for wrong in ("cần thơ", "đà lạt", "product manager", "minh khoa", "vinh", "backend"):
        assert wrong not in answer, wrong

    # Baseline: cùng thread thì nhớ, thread mới thì quên; không tạo User.md.
    same_thread = norm(baseline.reply("thu_trang", "learn", question)["response"])
    assert "thu trang" in same_thread and "hải phòng" in same_thread and "cần thơ" not in same_thread
    fresh = norm(baseline.reply("thu_trang", "fresh", question)["response"])
    assert "thu trang" not in fresh and "hải phòng" not in fresh
    assert baseline.memory_file_size("thu_trang") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    opening = "Mình tên là Thu Trang. Mình đang sống ở Hải Phòng."
    baseline.reply("reader", "long", opening)
    advanced.reply("reader", "long", opening)
    per_turn = []
    for idx in range(30):
        text = f"Báo cáo vận hành ngày {idx}: " + "độ trễ, chi phí GPU và chất lượng dữ liệu đều cần theo dõi. " * 6
        before = advanced.prompt_token_usage("long")
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)
        per_turn.append(advanced.prompt_token_usage("long") - before)

    base_load = baseline.prompt_token_usage("long")
    adv_load = advanced.prompt_token_usage("long")
    assert advanced.compaction_count("long") > 0
    assert 0 < adv_load < base_load / 2
    # Prompt mỗi lượt của Advanced bị chặn trên (không tăng tuyến tính theo lịch sử).
    assert max(per_turn[-10:]) <= max(per_turn[:10]) * 1.5
    # Nén xong vẫn nhớ fact ban đầu ở thread mới.
    answer = norm(advanced.reply("reader", "fresh", "Mình tên gì và đang ở đâu?")["response"])
    assert "thu trang" in answer and "hải phòng" in answer
