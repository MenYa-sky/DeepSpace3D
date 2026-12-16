"""Keep a single native renderer on its owning thread between timeline seeks."""

from collections import OrderedDict
from concurrent.futures import CancelledError, Future, TimeoutError
from contextlib import ExitStack
import logging
from queue import Empty, Queue
from threading import Condition, Event, Lock, Thread


class PreviewSession:
    """One scene upload, bounded frame memory and automatic idle release."""

    def __init__(self, *, max_bytes=48 * 1024**2, idle_seconds=15):
        self._lock = Lock()
        self._requests = None
        self._generation = 0
        self._max_bytes = max_bytes
        self._timeout = idle_seconds

    def release(self):
        with self._lock:
            if self._requests is not None:
                self._generation += 1
                self._requests.put(None)

    def sample(self, scene, setup, frame_key, upload, draw, cancel):
        future = Future()
        with self._lock:
            if self._requests is None:
                self._requests = Queue()
                Thread(target=self._run, args=(self._requests,), name="studio-still", daemon=True).start()
            self._requests.put((scene, setup, frame_key, upload, draw, cancel, future, self._generation))
        while not future.done():
            if cancel and cancel.is_set():
                raise CancelledError()
            try:
                return future.result(timeout=.03)
            except TimeoutError:
                continue
        return future.result()

    def _run(self, requests):
        with ExitStack() as resources:
            current = signature = handle = None
            frames = OrderedDict()
            size = 0
            while True:
                try:
                    item = requests.get(timeout=self._timeout)
                except Empty:
                    with self._lock:
                        if not requests.empty():
                            continue
                        if self._requests is requests:
                            self._requests = None
                        return
                if item is None:
                    current = handle = None
                    frames.clear()
                    size = 0
                    try:
                        resources.close()
                    except Exception:
                        # A failing driver must not strand a queued seek on
                        # this worker after its renderer was discarded.
                        logging.exception("Failed to release the preview renderer")
                    with self._lock:
                        if requests.empty():
                            self._requests = None
                            return
                    continue
                scene, setup, key, upload, draw, cancel, future, generation = item
                try:
                    if generation != self._generation or (cancel and cancel.is_set()):
                        raise CancelledError()
                    if current is not scene or setup != signature:
                        current = handle = None
                        frames.clear()
                        size = 0
                        resources.close()
                        handle = resources.enter_context(upload())
                        current, signature = scene, setup
                    if key in frames:
                        frames.move_to_end(key)
                    else:
                        frame, neutral, focus = draw(*handle)
                        cost = frame.nbytes + (0 if neutral is frame or neutral is None else neutral.nbytes)
                        frames[key] = (frame, neutral, focus), cost
                        size += cost
                    if generation != self._generation:
                        raise CancelledError()
                    future.set_result(frames[key][0])
                    while size > self._max_bytes:
                        size -= frames.popitem(last=False)[1][1]
                except BaseException as exc:
                    if not isinstance(exc, CancelledError):
                        current = None
                    future.set_exception(exc)
                finally:
                    # Releasing old requests also releases bound callbacks and their UI owners.
                    item = scene = upload = draw = future = frame = neutral = None


class ExploreSession:
    """Own one GPU context. Keep at most one pending pose while a draw is in flight."""

    def __init__(self, upload, draw, notify):
        self._wake = Condition()
        self._pending = None
        self._stop = Event()
        self._thread = Thread(target=self._run, args=(upload, draw, notify), name="studio-flight", daemon=False)
        self._thread.start()

    def request(self, pose, size):
        with self._wake:
            self._pending = pose, size
            self._wake.notify()

    def close(self):
        with self._wake:
            self._stop.set()
            self._wake.notify()

    def _run(self, upload, draw, notify):
        try:
            with upload(self._stop) as handle:
                while True:
                    with self._wake:
                        self._wake.wait_for(lambda: self._pending is not None or self._stop.is_set())
                        if self._stop.is_set():
                            return
                        pose, size = self._pending
                        self._pending = None
                    frame = draw(*handle, pose, size)
                    if not self._stop.is_set():
                        notify(self, pose, frame)
        except Exception as exc:
            if not self._stop.is_set():
                notify(self, None, str(exc) or type(exc).__name__)
