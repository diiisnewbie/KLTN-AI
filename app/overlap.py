"""Đoạn trùng nguyên văn giữa hai văn bản (so khớp theo từ, không gọi API)."""
import hashlib
import re
from difflib import SequenceMatcher

MIN_RUN = 8  # ít nhất 8 từ liên tiếp mới tính là chép nguyên văn


def _words(text: str) -> list[re.Match]:
    return list(re.finditer(r"\w+", text.lower()))


def shingles(texts: list[str]) -> list[int]:
    """Mã 64 bit của mọi cụm MIN_RUN từ liên tiếp (tách từ như spans): hai bài có mã chung ⇔ có đoạn trùng nguyên văn."""
    out = set()
    for t in texts:
        words = [m.group() for m in _words(t)]
        for i in range(len(words) - MIN_RUN + 1):
            digest = hashlib.blake2b(" ".join(words[i:i + MIN_RUN]).encode(), digest_size=8).digest()
            out.add(int.from_bytes(digest, "big", signed=True))
    return sorted(out)


def spans(a: str, b: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]], float]:
    """(đoạn trùng trong a, đoạn trùng trong b) theo vị trí ký tự, và tỉ lệ từ trùng so với văn bản ngắn hơn."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return [], [], 0.0
    matcher = SequenceMatcher(None, [m.group() for m in wa], [m.group() for m in wb], autojunk=False)
    sa, sb, copied = [], [], 0
    for block in matcher.get_matching_blocks():
        if block.size >= MIN_RUN:
            sa.append((wa[block.a].start(), wa[block.a + block.size - 1].end()))
            sb.append((wb[block.b].start(), wb[block.b + block.size - 1].end()))
            copied += block.size
    return sa, sb, copied / min(len(wa), len(wb))
