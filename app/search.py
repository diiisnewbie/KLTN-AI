"""Lưu sáng kiến vào kho, tìm sáng kiến tương tự (vector + full-text) và xếp mức trùng."""
import difflib
import json
import math
import re
from collections import Counter

from sqlalchemy import text

from app import overlap
from app.config import settings
from app.db import engine
from app.embedding import embed
from app.text import InnovationIn, content_hash, sections

# Trọng số khi gộp điểm các phần: giải pháp quyết định nhất
TOP_K = 5
COPIED_RATIO = 0.30  # ≥ 30% số từ là đoạn chép nguyên văn dài → Trùng cao
LEVELS = ("NONE", "SAME_TOPIC", "SUSPECTED", "DUPLICATE")

# Kho đối chiếu (D4): đã công nhận, hoặc đã nộp trong cùng đợt
# Kho đối chiếu: đã công nhận + đã nộp cùng đợt và vào kho TRƯỚC sáng kiến này (nộp sau so với nộp trước, không ngược lại).
# :later = true khi sáng kiến vừa sửa nhiều (> MAX_SMALL_CHANGE) — coi như nộp mới, so cả với sáng kiến nộp sau.
CORPUS = """d.id <> :id and (d.recognized or (d.round_id = :round and d.status <> 'DRAFT'
    and (:later or d.first_seen_at < (select first_seen_at from ai.documents where id = :id))))"""
MAX_SMALL_CHANGE = 0.20  # tỉ lệ nội dung thay đổi so với lần trước; ≤ mức này là sửa nhỏ


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    # giới hạn [0, 1]: S = trung bình có trọng số chỉ nằm trong [0, 1] khi mọi cosine không âm
    return min(1.0, max(0.0, dot / (na * nb))) if na and nb else 0.0


def weighted(section_scores: dict[str, float]) -> float:
    w = {s: getattr(settings(), f"w_{s}") for s in section_scores}
    total = sum(w.values())  # chỉ các phần cả hai bài cùng có; = 0 khi chỉ chung các phần trọng số 0
    return sum(w[s] * v for s, v in section_scores.items()) / total if total else 0.0


def level_of(score: float, copied: float) -> str:
    s = settings()
    if score >= s.t_duplicate or copied >= COPIED_RATIO:
        return "DUPLICATE"
    if score >= s.t_suspected:
        return "SUSPECTED"
    if score >= s.t_same_topic:
        return "SAME_TOPIC"
    return "NONE"


def rrf(*rankings: list[str], k: int = 60) -> list[str]:
    """Gộp nhiều bảng xếp hạng (Reciprocal Rank Fusion)."""
    score: Counter[str] = Counter()
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            score[doc_id] += 1 / (k + rank + 1)
    return [doc_id for doc_id, _ in score.most_common()]


def ts_query(text_: str, limit: int = 60) -> str:
    """Các cặp âm tiết hay gặp nhất (≈ từ ghép tiếng Việt) nối bằng OR cho to_tsquery('simple')."""
    words = re.findall(r"\w+", text_.lower())
    bigrams = Counter(f"{a} <-> {b}" for a, b in zip(words, words[1:]) if len(a) > 1 and len(b) > 1)
    return " | ".join(bg for bg, _ in bigrams.most_common(limit))


def changed_ratio(old: str, new: str) -> float:
    """Tỉ lệ từ thay đổi giữa hai bản (0 = giữ nguyên, 1 = viết lại hoàn toàn)."""
    return 1 - difflib.SequenceMatcher(None, old.split(), new.split()).ratio()


def _joined(secs: dict[str, str]) -> str:
    return " ".join(secs[k] for k in sorted(secs))


def index(doc: InnovationIn) -> float | None:
    """Upsert vào kho. Chỉ gọi embedding khi nội dung hoặc model embedding đổi.
    Trả tỉ lệ nội dung thay đổi so với bản đã có (None: sáng kiến mới vào kho)."""
    secs = sections(doc)
    h = content_hash(doc.title, secs)
    model = settings().embed_model
    with engine.connect() as conn:
        row = conn.execute(text("""
            select d.content_hash, min(c.embed_model) from ai.documents d
            left join ai.chunks c on c.document_id = d.id where d.id = :id group by d.content_hash"""),
            {"id": doc.id}).first()
    fresh = row is not None and row[0] == h and row[1] == model
    change = None
    if row is not None:
        if row[0] == h:
            change = 0.0
        else:
            with engine.connect() as conn:
                old_secs = dict(conn.execute(text("select section, text from ai.chunks where document_id = :id"),
                                             {"id": doc.id}).all())
            change = changed_ratio(_joined(old_secs), _joined(secs))
    vectors = None if fresh else embed(list(secs.values()))
    with engine.begin() as conn:
        conn.execute(text("""
            insert into ai.documents (id, title, round_id, academic_year, department_id, department_name,
                                      status, recognized, content_hash, synced_at, first_seen_at)
            values (:id, :title, :round, :year, :dep, :depname, :status, :rec, :h, now(),
                    coalesce(cast(:seen as timestamptz), now()))
            on conflict (id) do update set title = excluded.title, round_id = excluded.round_id,
                first_seen_at = coalesce(cast(:seen as timestamptz), ai.documents.first_seen_at),
                academic_year = excluded.academic_year, department_id = excluded.department_id,
                department_name = excluded.department_name, status = excluded.status,
                recognized = excluded.recognized, content_hash = excluded.content_hash, synced_at = now()"""),
            {"id": doc.id, "title": doc.title, "round": doc.roundId, "year": doc.academicYear,
             "dep": doc.departmentId, "depname": doc.departmentName, "status": doc.status,
             "rec": doc.recognized, "h": h, "seen": doc.submittedAt})
        if vectors is not None:
            conn.execute(text("delete from ai.chunks where document_id = :id"), {"id": doc.id})
            for (section, body), v in zip(secs.items(), vectors):
                conn.execute(text("""
                    insert into ai.chunks (document_id, section, text, embedding, embed_model)
                    values (:id, :s, :t, cast(:v as vector), :m)"""),
                    {"id": doc.id, "s": section, "t": body, "v": _vec(v), "m": model})
    return change


def _chunks(conn, doc_ids: list[str]) -> dict[str, dict[str, tuple[str, list[float]]]]:
    rows = conn.execute(text("""
        select document_id, section, text, embedding::text from ai.chunks
        where document_id = any(:ids)"""), {"ids": doc_ids})
    out: dict[str, dict[str, tuple[str, list[float]]]] = {}
    for doc_id, section, body, emb in rows:
        out.setdefault(doc_id, {})[section] = (body, json.loads(emb))
    return out


def pair_scores(a: dict[str, tuple[str, list[float]]], b: dict[str, tuple[str, list[float]]]) -> tuple[dict[str, float], float]:
    """Điểm giống từng phần chung và tỉ lệ chép nguyên văn lớn nhất giữa các phần."""
    shared = [s for s in a if s in b]
    scores = {s: round(cosine(a[s][1], b[s][1]), 4) for s in shared}
    # tỉ lệ chép tính trên toàn bộ nội dung (trừ tên), không lấy MAX từng phần: một ô trả lời ngắn giống nhau
    # ("Máy chủ và kết nối mạng của trường") từng làm cả phần giống 100% → Trùng cao giả
    copied = overlap.spans(body_text(texts(a)), body_text(texts(b)))[2]
    return scores, copied


def texts(secs: dict[str, tuple[str, list[float]]]) -> dict[str, str]:
    return {s: v[0] for s, v in secs.items()}


def body_text(secs: dict[str, str]) -> str:
    """Nội dung để đo chép nguyên văn: bỏ phần tổng quan (tên, lĩnh vực)."""
    return " ".join(secs[s] for s in ("problem", "solution", "result", "other") if s in secs)


def check(doc_id: str, round_id: str | None, include_later: bool = False,
          mine: dict[str, tuple[str, list[float]]] | None = None) -> dict:
    """mine: vector của sáng kiến truyền thẳng (bản nháp, không lưu kho); None = đọc từ kho."""
    params = {"id": doc_id, "round": round_id, "later": include_later}
    with engine.connect() as conn:
        if mine is None:
            mine = _chunks(conn, [doc_id]).get(doc_id, {})
        dense: list[str] = []
        for _, v in mine.values():
            dense += [r[0] for r in conn.execute(text(f"""
                select d.id from ai.chunks c join ai.documents d on d.id = c.document_id
                where {CORPUS} order by c.embedding <=> cast(:v as vector) limit 20"""),
                {**params, "v": _vec(v)})]
        dense = list(dict.fromkeys(dense))
        q = ts_query(" ".join(body for body, _ in mine.values()))
        lexical = [r[0] for r in conn.execute(text(f"""
            select d.id from ai.chunks c join ai.documents d on d.id = c.document_id
            where {CORPUS} and c.tsv @@ to_tsquery('simple', :q)
            group by d.id order by max(ts_rank_cd(c.tsv, to_tsquery('simple', :q))) desc limit 20"""),
            {**params, "q": q})] if q else []
        candidate_ids = rrf(dense, lexical)[: TOP_K * 2]
        theirs = _chunks(conn, candidate_ids)
        meta = {r.id: r for r in conn.execute(text("""
            select id, title, round_id, academic_year, department_name, recognized from ai.documents
            where id = any(:ids)"""), {"ids": candidate_ids})}

    candidates = []
    for cid in candidate_ids:
        scores, copied = pair_scores(mine, theirs.get(cid, {}))
        if not scores:
            continue
        score = round(weighted(scores), 4)
        m = meta[cid]
        candidates.append({
            "documentId": cid, "title": m.title, "roundId": m.round_id, "academicYear": m.academic_year,
            "departmentName": m.department_name, "recognized": m.recognized,
            "score": score, "sections": scores, "copiedRatio": round(copied, 4),
            "level": level_of(score, copied),
        })
    candidates.sort(key=lambda c: (LEVELS.index(c["level"]), c["score"]), reverse=True)
    candidates = [c for c in candidates if c["level"] != "NONE"][:TOP_K]
    top = candidates[0]["level"] if candidates else "NONE"
    return {"documentId": doc_id, "level": top, "candidates": candidates}


def check_draft(doc: InnovationIn) -> dict:
    """Kiểm tra bản nháp: embed trong bộ nhớ rồi bỏ, KHÔNG ghi kho (giữ đúng thứ tự nộp first_seen_at).
    So với mọi sáng kiến đã nộp cùng đợt + đã công nhận (nộp lúc này thì là người nộp sau cùng)."""
    secs = sections(doc)
    vectors = embed(list(secs.values()))
    mine = {s: (body, v) for (s, body), v in zip(secs.items(), vectors)}
    return check(doc.id, doc.roundId, include_later=True, mine=mine)


def diff(a: dict[str, str], b: dict[str, str], sims: dict[str, float]) -> list[dict]:
    """Từng phần của hai bên + vị trí đoạn trùng nguyên văn (để tô sáng)."""
    out = []
    for s in (s for s in ("overview", "problem", "solution", "result", "other") if s in a or s in b):
        ta, tb = a.get(s, ""), b.get(s, "")
        sa, sb, copied = overlap.spans(ta, tb)
        out.append({"section": s, "similarity": sims.get(s), "copiedRatio": round(copied, 4),
                    "a": {"text": ta, "spans": sa}, "b": {"text": tb, "spans": sb}})
    return out


def compare(a_id: str, b_id: str) -> dict | None:
    with engine.connect() as conn:
        docs = _chunks(conn, [a_id, b_id])
    if a_id not in docs or b_id not in docs:
        return None
    a, b = docs[a_id], docs[b_id]
    sims = {s: round(cosine(a[s][1], b[s][1]), 4) for s in a if s in b}
    return {"a": a_id, "b": b_id, "sections": diff(texts(a), texts(b), sims)}


def draft_other(doc: InnovationIn, other_id: str) -> tuple[bool, dict[str, str]] | None:
    """Sáng kiến mà bản nháp được so: đã công nhận, hoặc đã nộp cùng đợt (đúng kho của check_draft).
    Trả (đã công nhận?, nội dung từng phần); None nếu không thuộc kho đó."""
    with engine.connect() as conn:
        row = conn.execute(text("""
            select recognized from ai.documents where id = :other and id <> :id
              and (recognized or (round_id = :round and status <> 'DRAFT'))"""),
            {"other": other_id, "id": doc.id, "round": doc.roundId}).first()
        if row is None:
            return None
        theirs = _chunks(conn, [other_id]).get(other_id, {})
    return row[0], texts(theirs)


def compare_draft(doc: InnovationIn, other_id: str) -> dict | None:
    """[So sánh] cho bản nháp: không embed, không ghi kho. BE quyết định có cho tác giả xem chữ bên kia không."""
    other = draft_other(doc, other_id)
    if other is None:
        return None
    recognized, theirs = other
    return {"a": doc.id, "b": other_id, "recognized": recognized, "sections": diff(sections(doc), theirs, {})}


def remove(doc_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(text("delete from ai.pair_judgements where doc_a = :id or doc_b = :id"), {"id": doc_id})
        conn.execute(text("delete from ai.documents where id = :id"), {"id": doc_id})
