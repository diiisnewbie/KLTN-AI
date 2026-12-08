"""Ghép nội dung một sáng kiến thành các phần (section) để embed và so sánh."""
import hashlib
import json
import re
from datetime import datetime
import unicodedata

from pydantic import BaseModel

# Nhãn trường form → phần. Trường không khớp từ khoá nào vào "other".
SECTION_KEYWORDS = {
    "problem": ("vấn đề", "thực trạng", "hiện trạng", "sự cần thiết", "lý do", "mục tiêu"),
    "solution": ("giải pháp", "nội dung", "cách thức", "phương pháp", "quy trình", "mô tả"),
    "result": ("hiệu quả", "kết quả", "lợi ích", "khả năng áp dụng", "phạm vi áp dụng"),
}
SECTIONS = ("overview", "problem", "solution", "result", "other")
MAX_SECTION_CHARS = 20_000  # ~7–8K token tiếng Việt, dưới giới hạn 8.191 token của model embedding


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
        if clean(f.value):
            parts.setdefault(section_of(f.label or f.key), []).append(clean(f.value))
    out = {}
    for name in SECTIONS:
        text = " ".join(p for p in parts.get(name, []) if p)
        if text:
            out[name] = text[:MAX_SECTION_CHARS]
    return out


def content_hash(title: str, secs: dict[str, str]) -> str:
    raw = json.dumps({"title": clean(title), "sections": secs}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()
