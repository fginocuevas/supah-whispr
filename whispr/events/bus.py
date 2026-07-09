import logging
import queue
import threading
from collections import defaultdict
from collections.abc import Callable

from whispr.events.types import Event

logger = logging.getLogger(__name__)

_STOP = object()


class EventBus:
    """In-process pub/sub. publish() enqueues; a dispatcher thread delivers serially.

    All pipeline work runs on the dispatcher thread, which keeps publishers
    (keyboard hook thread, audio callback thread) non-blocking.
    """

    def __init__(self) -> None:
        self._handlers: dict[type, list[Callable[[Event], None]]] = defaultdict(list)
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def subscribe(self, event_type: type, handler: Callable[[Event], None]) -> None:
        self._handlers[event_type].append(handler)

    def publish(self, event: Event) -> None:
        self._queue.put(event)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._dispatch_loop, name="bus", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        self._queue.put(_STOP)
        self._thread.join(timeout=timeout)
        self._thread = None

    def wait_idle(self) -> None:
        self._queue.join()

    def _dispatch_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                for handler in self._handlers[type(item)]:
                    try:
                        handler(item)
                    except Exception:  # noqa: BLE001 - one bad handler must not kill the bus
                        logger.exception("handler failed for %r", item)
            finally:
                self._queue.task_done()
