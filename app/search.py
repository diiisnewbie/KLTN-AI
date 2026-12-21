"""Lưu sáng kiến vào kho và tìm các sáng kiến giống nhất (1 vector toàn bài, cosine). AI không kết luận trùng.
OpenAI không dùng được → tìm theo đoạn chữ trùng (check_text), vector tạo lại sau."""
import difflib
import logging

from sqlalchemy import text

from app import overlap
from app.config import settings
from app.db import engine
from app.embedding import AI_DOWN, embed
from app.text import SECTIONS, InnovationIn, body, compared, content_hash, sections

log = logging.getLogger(__name__)

# BE hiện 3 bài; lấy dư để BE còn đủ 3 sau khi lọc theo trạng thái hiện tại (kết quả lưu có thể cũ: bài kia bị từ chối sau đó)
TOP_K = 6
REJECTED = "('KHOA_REJECTED', 'TRUONG_REJECTED')"

# Kho đối chiếu: đã công nhận + đã nộp cùng đợt, chưa bị từ chối, vào kho TRƯỚC sáng kiến này (nộp sau so với nộp trước).
# :later = true khi sáng kiến vừa sửa nhiều (> MAX_SMALL_CHANGE) — coi như nộp mới, so cả với sáng kiến nộp sau.
CORPUS = f"""d.id <> :id and d.status not in {REJECTED} and (d.recognized or (d.round_id = :round and d.status <> 'DRAFT'
    and (:later or d.first_seen_at < (select first_seen_at from ai.documents where id = :id))))"""
# Cụm từ có ở quá nhiều bài là câu của biểu mẫu, không tính là chép.
# shortcut: ngưỡng ước lượng, chưa đo trên kho thật — danh sách text toàn câu mẫu thì hạ xuống
COMMON_MIN = 5
COMMON_RATIO = 0.20
MAX_SMALL_CHANGE = 0.20  # tỉ lệ nội dung thay đổi so với lần trước; ≤ mức này là sửa nhỏ


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7f}" for x in v) + "]"


def changed_ratio(old: str, new: str) -> float:
    """Tỉ lệ từ thay đổi giữa hai bản (0 = giữ nguyên, 1 = viết lại hoàn toàn)."""
    return 1 - difflib.SequenceMatcher(None, old.split(), new.split()).ratio()


def _joined(secs: dict[str, str]) -> str:
    return " ".join(secs[k] for k in sorted(secs))


def _texts(conn, doc_ids: list[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for doc_id, section, body_ in conn.execute(text(
            "select document_id, section, text from ai.chunks where document_id = any(:ids)"), {"ids": doc_ids}):
        out.setdefault(doc_id, {})[section] = body_
    return out


def index(doc: InnovationIn) -> tuple[float | None, bool]:
    """Upsert vào kho. Chỉ gọi embedding khi nội dung hoặc model embedding đổi. OpenAI lỗi → vẫn lưu, bỏ vector (cũ) để lần sau tạo lại.
    Trả (tỉ lệ nội dung thay đổi so với bản đã có — None: sáng kiến mới vào kho; có vector đúng nội dung không)."""
    secs = sections(doc)
    h = content_hash(doc.title, secs)
    model = settings().embed_model
    with engine.connect() as conn:
        row = conn.execute(text("select content_hash, embed_model, shingles is not null from ai.documents where id = :id"), {"id": doc.id}).first()
        old = _texts(conn, [doc.id]).get(doc.id, {}) if row is not None and row[0] != h else None
    change = None if row is None else 0.0 if old is None else changed_ratio(_joined(old), _joined(secs))
    fresh = row is not None and row[0] == h and row[1] == model
    vector = None
    if not fresh:
        try:
            vector = _vec(embed([body(secs)])[0])
        except AI_DOWN as e:
            log.warning("không tạo được vector cho %s, lưu không vector: %s", doc.id, e)
    grams = None if row is not None and row[0] == h and row[2] else overlap.shingles(compared(secs))
    with engine.begin() as conn:
        conn.execute(text("""
            insert into ai.documents (id, title, round_id, academic_year, department_id, department_name,
                                      status, recognized, content_hash, synced_at, first_seen_at, embedding, embed_model, shingles)
            values (:id, :title, :round, :year, :dep, :depname, :status, :rec, :h, now(),
                    coalesce(cast(:seen as timestamptz), now()), cast(:v as vector), :m, cast(:grams as bigint[]))
            on conflict (id) do update set title = excluded.title, round_id = excluded.round_id,
                first_seen_at = coalesce(cast(:seen as timestamptz), ai.documents.first_seen_at),
                academic_year = excluded.academic_year, department_id = excluded.department_id,
                department_name = excluded.department_name, status = excluded.status,
                recognized = excluded.recognized, content_hash = excluded.content_hash, synced_at = now(),
                embedding = case when :fresh then ai.documents.embedding else excluded.embedding end,
                embed_model = case when :fresh then ai.documents.embed_model else excluded.embed_model end,
                shingles = coalesce(excluded.shingles, ai.documents.shingles)"""),
            {"id": doc.id, "title": doc.title, "round": doc.roundId, "year": doc.academicYear,
             "dep": doc.departmentId, "depname": doc.departmentName, "status": doc.status,
             "rec": doc.recognized, "h": h, "seen": doc.submittedAt, "v": vector, "m": None if vector is None else model,
             "fresh": fresh, "grams": grams})
        if not fresh:  # chữ từng phần: chỉ để [So sánh] tô đoạn trùng
            conn.execute(text("delete from ai.chunks where document_id = :id"), {"id": doc.id})
            for section, body_ in secs.items():
                conn.execute(text("insert into ai.chunks (document_id, section, text) values (:id, :s, :t)"),
                             {"id": doc.id, "s": section, "t": body_})
    return change, fresh or vector is not None


def check(doc_id: str, round_id: str | None, include_later: bool = False, vector: list[float] | None = None) -> dict:
    """TOP_K sáng kiến gần nhất trong kho đối chiếu. vector: của bản nháp (không lưu kho); None = đọc từ kho."""
    params = {"id": doc_id, "round": round_id, "later": include_later}
    with engine.connect() as conn:
        v = _vec(vector) if vector is not None else conn.execute(
            text("select embedding::text from ai.documents where id = :id"), params).scalar()
        rows = [] if v is None else conn.execute(text(f"""
            select id, title, round_id, academic_year, department_name, recognized from ai.documents d
            where {CORPUS} and d.embedding is not null
            order by d.embedding <=> cast(:v as vector) limit :k"""), {**params, "v": v, "k": TOP_K}).all()
    return _result(doc_id, "AI", rows)


def _result(doc_id: str, method: str, rows) -> dict:
    """method: AI (vector) | TEXT (đoạn chữ trùng, khi OpenAI không dùng được)."""
    return {"documentId": doc_id, "method": method, "candidates": [
        {"documentId": r.id, "title": r.title, "roundId": r.round_id, "academicYear": r.academic_year,
         "departmentName": r.department_name, "recognized": r.recognized} for r in rows]}


def check_text(doc_id: str, round_id: str | None, grams: list[int], include_later: bool = False) -> dict:
    """TOP_K sáng kiến có nhiều cụm 8 từ trùng nhất, cùng kho đối chiếu với check. Chỉ mục GIN chỉ lấy bài có chung cụm.
    Rỗng khi không bài nào có đoạn trùng nguyên văn."""
    with engine.connect() as conn:
        # Postgres ước lượng sai phép && với mảng dài, tự chọn quét cả bảng: đo 2.000 bài 7 giây, đi theo GIN dưới 0,5 giây
        conn.execute(text("set local enable_seqscan = off"))
        rows = conn.execute(text(f"""
            with cand as materialized (
                select id, title, round_id, academic_year, department_name, recognized, shingles from ai.documents d
                where {CORPUS} and d.shingles && cast(:grams as bigint[])),
            hits as (select c.id, h from cand c cross join lateral unnest(c.shingles) h
                     where h in (select unnest(cast(:grams as bigint[])))),
            rare as (select h from hits group by h
                     having count(*) <= greatest(:common_min, :common_ratio * (select count(*) from ai.documents)))
            select c.id, c.title, c.round_id, c.academic_year, c.department_name, c.recognized
            from cand c join (select id, count(*) n from hits join rare using (h) group by id) s using (id)
            order by s.n desc, c.id limit :k"""),
            {"id": doc_id, "round": round_id, "later": include_later, "grams": grams, "k": TOP_K,
             "common_min": COMMON_MIN, "common_ratio": COMMON_RATIO}).all()
    return _result(doc_id, "TEXT", rows)


def check_draft(doc: InnovationIn) -> dict:
    """Kiểm tra bản nháp: embed trong bộ nhớ rồi bỏ, KHÔNG ghi kho (giữ đúng thứ tự nộp first_seen_at).
    So với mọi sáng kiến đã nộp cùng đợt + đã công nhận (nộp lúc này thì là người nộp sau cùng)."""
    secs = sections(doc)
    try:
        vector = embed([body(secs)])[0]
    except AI_DOWN as e:
        log.warning("nháp %s: tìm theo chữ trùng vì %s", doc.id, e)
        return check_text(doc.id, doc.roundId, overlap.shingles(compared(secs)), include_later=True)
    return check(doc.id, doc.roundId, include_later=True, vector=vector)


def diff(a: dict[str, str], b: dict[str, str]) -> list[dict]:
    """Từng phần của hai bên + vị trí đoạn trùng nguyên văn (để tô sáng)."""
    out = []
    for s in (s for s in SECTIONS if s in a or s in b):
        ta, tb = a.get(s, ""), b.get(s, "")
        sa, sb, _ = overlap.spans(ta, tb)
        out.append({"section": s, "a": {"text": ta, "spans": sa}, "b": {"text": tb, "spans": sb}})
    return out


def compare(a_id: str, b_id: str) -> dict | None:
    with engine.connect() as conn:
        docs = _texts(conn, [a_id, b_id])
    if a_id not in docs or b_id not in docs:
        return None
    return {"a": a_id, "b": b_id, "sections": diff(docs[a_id], docs[b_id])}


def draft_other(doc: InnovationIn, other_id: str) -> tuple[bool, dict[str, str]] | None:
    """Sáng kiến mà bản nháp được so: đã công nhận, hoặc đã nộp cùng đợt (đúng kho của check_draft).
    Trả (đã công nhận?, nội dung từng phần); None nếu không thuộc kho đó."""
    with engine.connect() as conn:
        row = conn.execute(text(f"""
            select recognized from ai.documents where id = :other and id <> :id and status not in {REJECTED}
              and (recognized or (round_id = :round and status <> 'DRAFT'))"""),
            {"other": other_id, "id": doc.id, "round": doc.roundId}).first()
        if row is None:
            return None
        theirs = _texts(conn, [other_id]).get(other_id, {})
    return row[0], theirs


def compare_draft(doc: InnovationIn, other_id: str) -> dict | None:
    """[So sánh] cho bản nháp: không embed, không ghi kho. BE quyết định có cho tác giả xem chữ bên kia không."""
    other = draft_other(doc, other_id)
    if other is None:
        return None
    recognized, theirs = other
    return {"a": doc.id, "b": other_id, "recognized": recognized, "sections": diff(sections(doc), theirs)}


def remove(doc_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(text("delete from ai.documents where id = :id"), {"id": doc_id})
