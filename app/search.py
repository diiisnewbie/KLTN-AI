"""Lưu sáng kiến vào kho, tìm sáng kiến tương tự (vector + full-text) và xếp mức trùng."""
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
WEIGHTS = {"solution": 0.40, "problem": 0.20, "overview": 0.20, "result": 0.15, "other": 0.05}
TOP_K = 5
COPIED_RATIO = 0.30  # ≥ 30% số từ là đoạn chép nguyên văn dài → Trùng cao
LEVELS = ("NONE", "SAME_TOPIC", "SUSPECTED", "DUPLICATE")

# Kho đối chiếu (D4): đã công nhận, hoặc đã nộp trong cùng đợt
CORPUS = "d.id <> :id and (d.recognized or (d.round_id = :round and d.status <> 'DRAFT'))"


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def weighted(section_scores: dict[str, float]) -> float:
    total = sum(WEIGHTS[s] for s in section_scores)
    return sum(WEIGHTS[s] * v for s, v in section_scores.items()) / total if total else 0.0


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


def index(doc: InnovationIn) -> dict[str, str]:
    """Upsert vào kho. Chỉ gọi embedding khi nội dung hoặc model embedding đổi."""
    secs = sections(doc)
    h = content_hash(doc.title, secs)
    model = settings().embed_model
    with engine.connect() as conn:
        row = conn.execute(text("""
            select d.content_hash, min(c.embed_model) from ai.documents d
            left join ai.chunks c on c.document_id = d.id where d.id = :id group by d.content_hash"""),
            {"id": doc.id}).first()
    fresh = row is not None and row[0] == h and row[1] == model
    vectors = None if fresh else embed(list(secs.values()))
    with engine.begin() as conn:
        conn.execute(text("""
            insert into ai.documents (id, title, round_id, academic_year, department_id, department_name,
                                      status, recognized, content_hash, synced_at)
            values (:id, :title, :round, :year, :dep, :depname, :status, :rec, :h, now())
            on conflict (id) do update set title = excluded.title, round_id = excluded.round_id,
                academic_year = excluded.academic_year, department_id = excluded.department_id,
                department_name = excluded.department_name, status = excluded.status,
                recognized = excluded.recognized, content_hash = excluded.content_hash, synced_at = now()"""),
            {"id": doc.id, "title": doc.title, "round": doc.roundId, "year": doc.academicYear,
             "dep": doc.departmentId, "depname": doc.departmentName, "status": doc.status,
             "rec": doc.recognized, "h": h})
        if vectors is not None:
            conn.execute(text("delete from ai.chunks where document_id = :id"), {"id": doc.id})
            for (section, body), v in zip(secs.items(), vectors):
                conn.execute(text("""
                    insert into ai.chunks (document_id, section, text, embedding, embed_model)
                    values (:id, :s, :t, cast(:v as vector), :m)"""),
                    {"id": doc.id, "s": section, "t": body, "v": _vec(v), "m": model})
    return secs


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
    copied = max((overlap.spans(a[s][0], b[s][0])[2] for s in shared if s != "overview"), default=0.0)
    return scores, copied


def check(doc_id: str, round_id: str | None) -> dict:
    params = {"id": doc_id, "round": round_id}
    with engine.connect() as conn:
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


def compare(a_id: str, b_id: str) -> dict | None:
    with engine.connect() as conn:
        docs = _chunks(conn, [a_id, b_id])
    if a_id not in docs or b_id not in docs:
        return None
    a, b = docs[a_id], docs[b_id]
    out = []
    for s in (s for s in ("overview", "problem", "solution", "result", "other") if s in a or s in b):
        ta, tb = a.get(s, ("", []))[0], b.get(s, ("", []))[0]
        sa, sb, copied = overlap.spans(ta, tb)
        sim = round(cosine(a[s][1], b[s][1]), 4) if s in a and s in b else None
        out.append({"section": s, "similarity": sim, "copiedRatio": round(copied, 4),
                    "a": {"text": ta, "spans": sa}, "b": {"text": tb, "spans": sb}})
    return {"a": a_id, "b": b_id, "sections": out}


def remove(doc_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(text("delete from ai.pair_judgements where doc_a = :id or doc_b = :id"), {"id": doc_id})
        conn.execute(text("delete from ai.documents where id = :id"), {"id": doc_id})
