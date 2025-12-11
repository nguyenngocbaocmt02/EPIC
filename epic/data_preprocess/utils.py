from __future__ import annotations

from typing import Any, Callable
import multiprocessing

def run_with_timeout(func: Callable, timeout: float = 60, *args, **kwargs) -> Any:
    def _worker(queue: multiprocessing.Queue, func: Callable, args: tuple, kwargs: dict):
        result = func(*args, **kwargs)
        queue.put(result)

    queue = multiprocessing.Queue()
    process = multiprocessing.Process(target=_worker, args=(queue, func, args, kwargs))
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join()
        print(f"Function {func.__name__} timed out after {timeout} seconds.")
        return False

    if not queue.empty():
        return queue.get()

    raise RuntimeError(f"Function {func.__name__} failed to return a result.")
