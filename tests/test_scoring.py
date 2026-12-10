import os

os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://u:p@localhost/x")
os.environ.setdefault("INTERNAL_KEY", "k" * 32)

from app import overlap, search  # noqa: E402
from app.text import Field, InnovationIn, section_of, sections  # noqa: E402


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


def test_levels():
    assert search.level_of(0.90, 0) == "DUPLICATE"
    assert search.level_of(0.77, 0) == "SUSPECTED"
    assert search.level_of(0.60, 0) == "SAME_TOPIC"
    assert search.level_of(0.40, 0) == "NONE"
    assert search.level_of(0.40, 0.5) == "DUPLICATE"  # chép nguyên văn dài


def test_weighted_renormalizes_over_shared_sections():
    assert search.weighted({"solution": 0.9}) == 0.9
    assert abs(search.weighted({"overview": 0.6, "solution": 0.8}) - (0.17 * 0.6 + 0.83 * 0.8)) < 1e-9
    assert search.weighted({"solution": 1.0, "problem": 0.4}) == 1.0  # vấn đề có trọng số 0
    assert search.weighted({"problem": 0.9, "result": 0.9}) == 0.0  # chỉ chung các phần trọng số 0


def test_rrf_prefers_docs_in_both_rankings():
    assert search.rrf(["a", "b"], ["b", "c"])[0] == "b"


def test_overlap_finds_long_copied_run():
    a = "hệ thống chatbot trả lời tự động các câu hỏi tuyển sinh của thí sinh mỗi năm"
    b = "chúng tôi xây dựng hệ thống chatbot trả lời tự động các câu hỏi tuyển sinh của thí sinh"
    sa, sb, ratio = overlap.spans(a, b)
    assert len(sa) == 1 and a[sa[0][0]:sa[0][1]].startswith("hệ thống chatbot")
    assert ratio > 0.7
    assert overlap.spans("một hai ba", "bốn năm sáu")[2] == 0


def test_final_level_llm_decides_except_long_copy():
    from app import judge
    assert judge.final_level("DUPLICATE", "SAME_TOPIC", 0.0) == "SAME_TOPIC"
    assert judge.final_level("SUSPECTED", None, 0.0) == "SUSPECTED"
    assert judge.final_level("SUSPECTED", "NONE", 0.5) == "DUPLICATE"
    assert judge.final_level("DUPLICATE", "NONE", 0.0) == "SAME_TOPIC"  # không để cặp S cao biến mất
    assert judge.final_level("SUSPECTED", "NONE", 0.0) == "NONE"


def test_changed_ratio_small_edit_vs_rewrite():
    old = "xây dựng chatbot trả lời câu hỏi tuyển sinh từ kho câu hỏi thường gặp của khoa"
    assert search.changed_ratio(old, old) == 0
    assert search.changed_ratio(old, old + " hằng năm") <= search.MAX_SMALL_CHANGE
    assert search.changed_ratio(old, "số hoá quy trình mượn trả thiết bị phòng thí nghiệm bằng mã QR") > search.MAX_SMALL_CHANGE


def test_groups_join_chained_pairs():
    from app.scans import groups_of
    pairs = [{"a": "A", "b": "B"}, {"a": "B", "b": "C"}, {"a": "D", "b": "E"}]
    assert groups_of(pairs) == [["A", "B", "C"], ["D", "E"]]


def test_mass_removal_guard():
    from app.sync import mass_removal
    assert not mass_removal(5, 10)       # ít sáng kiến: dọn bình thường
    assert not mass_removal(15, 100)     # 15% kho
    assert mass_removal(30, 100)         # 30% kho → chặn
    assert mass_removal(11, 11)          # BE trả rỗng → chặn


def test_short_identical_answer_is_not_a_copy():
    """L-01: một ô trả lời ngắn giống nhau không được làm cả cặp thành 'chép nguyên văn'."""
    same = "Máy chủ và kết nối mạng của trường để triển khai hệ thống"
    a = {"solution": ("Hệ thống đặt lịch phòng máy theo tiết, cài tác tử giám sát phần cứng trên từng máy, tự tạo phiếu sửa chữa khi phát hiện lỗi và báo cáo hiệu suất sử dụng theo tháng cho khoa.", []),
         "other": (same, [])}
    b = {"solution": ("Ứng dụng điểm danh sinh viên bằng nhận dạng khuôn mặt, so khớp đặc trưng với ảnh đăng ký và xác nhận vị trí bằng GPS cùng Wi-Fi của phòng học trong giờ học.", []),
         "other": (same, [])}
    copied = search.pair_scores({k: (t, [1.0]) for k, (t, _) in a.items()}, {k: (t, [1.0]) for k, (t, _) in b.items()})[1]
    assert copied < search.COPIED_RATIO
    a["solution"] = b["solution"]  # chép nguyên phần giải pháp → vẫn là chép
    copied = search.pair_scores({k: (t, [1.0]) for k, (t, _) in a.items()}, {k: (t, [1.0]) for k, (t, _) in b.items()})[1]
    assert copied >= search.COPIED_RATIO


def test_diff_marks_copied_run_per_section():
    run = "hệ thống điểm danh bằng mã QR quét trên điện thoại của sinh viên trong lớp học"
    out = {d["section"]: d for d in search.diff({"solution": "Chúng tôi xây dựng " + run, "problem": "khác hẳn"},
                                                {"solution": run + " mỗi buổi."}, {"solution": 0.9})}
    sol = out["solution"]
    assert sol["similarity"] == 0.9 and sol["a"]["spans"] and sol["b"]["spans"]
    assert sol["a"]["text"][slice(*sol["a"]["spans"][0])].startswith("hệ thống")
    assert out["problem"]["b"]["text"] == "" and out["problem"]["a"]["spans"] == []


def test_cosine_clipped_to_unit_interval():
    assert search.cosine([1, 0], [-1, 0]) == 0.0
    assert search.cosine([1, 0], [1, 0]) == 1.0
    assert search.cosine([0, 0], [1, 0]) == 0.0
