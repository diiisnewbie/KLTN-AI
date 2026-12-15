import os

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://u:p@localhost/x")
os.environ.setdefault("INTERNAL_KEY", "k" * 32)

from app import overlap, search  # noqa: E402
from app.text import Field, InnovationIn, body, section_of, sections  # noqa: E402


def test_section_mapping():
    assert section_of("Mô tả giải pháp") == "solution"
    assert section_of("Thực trạng trước khi áp dụng") == "problem"
    assert section_of("Hiệu quả kinh tế - xã hội") == "result"
    assert section_of("Tài liệu đính kèm") == "other"
    # nhãn Mẫu 2 đều chứa "giải pháp"
    assert section_of("Tình trạng giải pháp đã biết") == "problem"
    assert section_of("Mục đích của giải pháp") == "problem"
    assert section_of("Nội dung giải pháp") == "solution"
    assert section_of("Hiệu quả, lợi ích thu được hoặc dự kiến có thể thu được do áp dụng giải pháp") == "result"
    assert section_of("Cam kết không sao chép hoặc vi phạm bản quyền") == "skip"
    # ô hành chính giống nhau ở mọi bài cùng khoa → bỏ, kẻo phần "khác" giống giả tạo
    assert section_of("Khoa/Viện") == "skip"
    assert section_of("Địa điểm, thời gian") == "skip"
    assert section_of("Danh sách tác giả") == "skip"
    # điều kiện áp dụng: câu chung, lặp ở Mẫu 1 và 2 → bỏ (người dùng tưởng trùng vì phần này)
    assert section_of("Các điều kiện cần thiết để áp dụng sáng kiến") == "skip"


def test_sections_drop_empty_and_group():
    doc = InnovationIn(id="x", title="Chatbot", status="SUBMITTED", fields=[
        Field(label="Giải pháp", value="Dùng LLM"), Field(label="Nội dung", value="trả lời FAQ"),
        Field(label="Hiệu quả", value="  "), Field(label="Nội dung", value="trả lời FAQ")])
    # mỗi ô một dòng; ô lặp nguyên văn (cùng câu ở Mẫu 1 và Mẫu 2) chỉ giữ một lần
    assert sections(doc) == {"overview": "Chatbot", "solution": "Dùng LLM\ntrả lời FAQ"}


def test_overlap_finds_long_copied_run():
    a = "hệ thống chatbot trả lời tự động các câu hỏi tuyển sinh của thí sinh mỗi năm"
    b = "chúng tôi xây dựng hệ thống chatbot trả lời tự động các câu hỏi tuyển sinh của thí sinh"
    sa, sb, ratio = overlap.spans(a, b)
    assert len(sa) == 1 and a[sa[0][0]:sa[0][1]].startswith("hệ thống chatbot")
    assert ratio > 0.7
    assert overlap.spans("một hai ba", "bốn năm sáu")[2] == 0


def test_changed_ratio_small_edit_vs_rewrite():
    old = "xây dựng chatbot trả lời câu hỏi tuyển sinh từ kho câu hỏi thường gặp của khoa"
    assert search.changed_ratio(old, old) == 0
    assert search.changed_ratio(old, old + " hằng năm") <= search.MAX_SMALL_CHANGE
    assert search.changed_ratio(old, "số hoá quy trình mượn trả thiết bị phòng thí nghiệm bằng mã QR") > search.MAX_SMALL_CHANGE


def test_mass_removal_guard():
    from app.sync import mass_removal
    assert not mass_removal(5, 10)       # ít sáng kiến: dọn bình thường
    assert not mass_removal(15, 100)     # 15% kho
    assert mass_removal(30, 100)         # 30% kho → chặn
    assert mass_removal(11, 11)          # BE trả rỗng → chặn


def test_diff_marks_copied_run_per_section():
    run = "hệ thống điểm danh bằng mã QR quét trên điện thoại của sinh viên trong lớp học"
    out = {d["section"]: d for d in search.diff({"solution": "Chúng tôi xây dựng " + run, "problem": "khác hẳn"},
                                                {"solution": run + " mỗi buổi."})}
    sol = out["solution"]
    assert sol["a"]["spans"] and sol["b"]["spans"]
    assert sol["a"]["text"][slice(*sol["a"]["spans"][0])].startswith("hệ thống")
    assert out["problem"]["b"]["text"] == "" and out["problem"]["a"]["spans"] == []


def test_body_skips_overview_unless_alone():
    assert body({"overview": "Chatbot tuyển sinh", "problem": "Hỏi lặp lại", "solution": "Dùng LLM"}) == "Hỏi lặp lại\nDùng LLM"
    assert body({"overview": "Chatbot tuyển sinh"}) == "Chatbot tuyển sinh"


def test_round_end_removals_not_counted_as_mass_removal():
    from types import SimpleNamespace as R
    from app.sync import unexpected_removals
    rows = [R(id="kept", round_id="r1", recognized=False),
            R(id="ended", round_id="r1", recognized=False),     # đợt r1 đã công bố, chưa công nhận → rời kho theo quy tắc
            R(id="lost-rec", round_id="r1", recognized=True),   # đã công nhận mà BE không trả → bất thường
            R(id="lost", round_id="r2", recognized=False)]      # đợt chưa công bố mà BE không trả → bất thường
    assert unexpected_removals(rows, {"kept"}, {"r1"}) == ["lost-rec", "lost"]


def test_corpus_excludes_rejected():
    assert "KHOA_REJECTED" in search.CORPUS and "TRUONG_REJECTED" in search.CORPUS
