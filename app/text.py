"""Ghép nội dung một sáng kiến thành các phần (section) để embed và so sánh."""
import hashlib
import json
import re
from datetime import datetime
import unicodedata

from pydantic import BaseModel

# Nhãn trường form → phần, xét theo thứ tự (khớp đầu tiên thắng). Trường không khớp từ khoá nào vào "other".
# "giải pháp" đứng cuối: nhãn Mẫu 2 đều chứa nó ("Tình trạng giải pháp đã biết", "Hiệu quả … áp dụng giải pháp").
# "skip": ô giống nhau ở mọi sáng kiến (cam kết, kính gửi…) hoặc trùng tên → bỏ, kẻo đẩy điểm giống nhau lên giả tạo.
SECTION_KEYWORDS = {
    "skip": ("cam kết", "bảo mật", "kính gửi", "lĩnh vực", "lĩnh vựa", "chủ đầu tư", "tên sáng kiến",  # "lĩnh vựa": nhãn gõ sai của Mẫu 1
             "khoa/viện", "địa điểm, thời gian", "danh sách tác giả",  # hành chính: giống nhau ở mọi bài cùng khoa
             "điều kiện cần thiết"),  # "điều kiện áp dụng": câu chung (máy chủ, mạng…), lặp ở Mẫu 1 và 2, không mô tả sáng kiến
    "result": ("hiệu quả", "kết quả", "lợi ích", "khả năng áp dụng", "phạm vi áp dụng"),
    "problem": ("vấn đề", "thực trạng", "hiện trạng", "tình trạng", "sự cần thiết", "lý do", "mục tiêu", "mục đích"),
    "solution": ("giải pháp", "nội dung", "cách thức", "phương pháp", "quy trình", "mô tả"),
}
SECTIONS = ("overview", "problem", "solution", "result", "other")
MAX_SECTION_CHARS = 15_000  # tiếng Việt ~2,4 ký tự/token: 20.000 ký tự đã vượt 8.191 token của model embedding (lỗi 502), 16.000 vẫn chạy


class Field(BaseModel):
    key: str = ""
    label: str = ""
    value: str = ""


class InnovationIn(BaseModel):
    id: str
    title: str
    basicText: str | None = None  # BE gửi null khi sáng kiến không có mô tả
    status: str
    recognized: bool = False
    roundId: str | None = None
    academicYear: str | None = None
    departmentId: str | None = None
    departmentName: str | None = None
    fields: list[Field] = []
    submittedAt: datetime | None = None  # ngày nộp ở BE — thứ tự "nộp trước / nộp sau"


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def section_of(label: str) -> str:
    label = clean(label).lower()
    for section, words in SECTION_KEYWORDS.items():
        if any(w in label for w in words):
            return section
    return "other"


def sections(doc: InnovationIn) -> dict[str, str]:
    parts: dict[str, list[str]] = {"overview": [clean(doc.title), clean(doc.basicText)]}
    for f in doc.fields:
        section = section_of(f.label or f.key)
        if clean(f.value) and section != "skip":
            parts.setdefault(section, []).append(clean(f.value))
    out = {}
    for name in SECTIONS:
        text = "\n".join(dict.fromkeys(p for p in parts.get(name, []) if p))  # mỗi ô một dòng, bỏ ô lặp nguyên văn
        if text:
            out[name] = text[:MAX_SECTION_CHARS]
    return out


def compared(secs: dict[str, str]) -> list[str]:
    """Các phần đem đi tìm bài giống: mọi phần trừ tổng quan (tên, mô tả ngắn dễ giống nhau giữa các bài cùng chủ đề).
    Bài chỉ có tổng quan thì dùng tổng quan."""
    return [secs[s] for s in SECTIONS[1:] if s in secs] or [secs.get("overview", "")]


def body(secs: dict[str, str]) -> str:
    """Nội dung để embed."""
    return "\n".join(compared(secs))[:MAX_SECTION_CHARS]


def content_hash(title: str, secs: dict[str, str]) -> str:
    raw = json.dumps({"title": clean(title), "sections": secs}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()
