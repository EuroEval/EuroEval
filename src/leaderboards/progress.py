"""Progress displays for work whose duration cannot be measured in advance."""

from __future__ import annotations

import contextlib
import threading
import typing as t

from tqdm.auto import tqdm


@contextlib.contextmanager
def action_progress(*, description: str) -> t.Iterator[None]:
    """Show elapsed time while an opaque blocking action runs.

    The display deliberately has no total or completion percentage. It is closed
    and its refresher joined on every exit, including cancellation.

    Args:
        description: Short description of the blocking action.
    """
    bar = tqdm(total=None, desc=description, bar_format="{desc}: {elapsed}")
    stopped = threading.Event()

    def refresh() -> None:
        """Refresh elapsed time until the action has finished."""
        while not stopped.wait(1):
            bar.refresh()

    refresher = threading.Thread(target=refresh, daemon=True)
    refresher.start()
    try:
        yield
    finally:
        stopped.set()
        refresher.join()
        bar.close()
