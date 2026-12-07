"""Bound wall-clock waiting in model tools without changing Harness scheduling."""
import queue
import threading
import time


def before_deadline(operation, deadline, *, on_timeout=None, dispose_late=None):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('recognition_deadline: reserved closing time reached')
    results = queue.Queue(maxsize=1)
    expired=threading.Event();lock=threading.Lock()

    def run():
        try:
            value=operation()
            with lock:
                if expired.is_set():
                    if dispose_late:dispose_late(value)
                else:results.put((True,value))
        except Exception as exc:
            with lock:
                if not expired.is_set():results.put((False,exc))
    # A stalled socket must not block the MCP tool response or final saving.
    # The underlying request keeps its original reservation; it is not retried.
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        success, value = results.get(timeout=remaining)
    except queue.Empty:
        with lock:
            expired.set()
            try:
                success,value=results.get_nowait()
                if success and dispose_late:dispose_late(value)
            except queue.Empty:pass
        if on_timeout:on_timeout()
        raise TimeoutError('recognition_deadline: request did not finish before reserved closing time') from None
    if not success:
        raise value
    return value
