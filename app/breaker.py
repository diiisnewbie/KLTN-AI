"""Circuit breaker cho OpenAI: lỗi liên tiếp → ngừng gọi một lúc, thử lại bằng MỘT lần gọi rồi mới mở lại.
CLOSED (gọi bình thường) → OPEN (không gọi, bên gọi dùng đường dự phòng) → HALF_OPEN (một lần gọi thử) → CLOSED / OPEN."""
import threading
import time


class CircuitOpen(Exception):
    pass


class CircuitBreaker:
    # shortcut: trạng thái trong RAM của 1 tiến trình; chạy nhiều worker thì mỗi worker tự ngắt riêng → chuyển sang DB/Redis khi scale.
    def __init__(self, threshold: int, clock=time.monotonic):
        self._threshold = threshold
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._failures = 0
        self._retry_at = 0.0
        self._reason: str | None = None

    def before_call(self) -> None:
        """Gọi trước mỗi lần gọi ra ngoài; sau đó phải báo đúng một trong success / failure / release."""
        with self._lock:
            if self._state == "CLOSED":
                return
            if self._state == "HALF_OPEN" or self._clock() < self._retry_at:
                raise CircuitOpen(self._reason or "OpenAI đang tạm ngắt")
            self._state = "HALF_OPEN"  # chỉ luồng này được gọi thử

    def success(self) -> None:
        with self._lock:
            self._state, self._failures, self._reason = "CLOSED", 0, None

    def failure(self, reason: str, pause_s: float, trip: bool = False) -> None:
        """trip: ngắt ngay, không đợi đủ số lỗi (hết tiền, sai khoá — gọi lại cũng vô ích)."""
        with self._lock:
            self._failures += 1
            self._reason = reason
            if trip or self._state == "HALF_OPEN" or self._failures >= self._threshold:
                self._state, self._retry_at = "OPEN", self._clock() + pause_s

    def release(self) -> None:
        """Rốt cuộc không gọi ra ngoài (vd. hết ngân sách): trả lượt gọi thử cho lần sau."""
        with self._lock:
            if self._state == "HALF_OPEN":
                self._state = "OPEN"

    def status(self) -> dict:
        with self._lock:
            return {"state": self._state, "reason": self._reason}
