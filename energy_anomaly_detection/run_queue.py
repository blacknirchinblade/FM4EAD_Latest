"""The models of the last run that still wait here. They can be left out while it runs, such as for another computer."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from questionary import Choice

from energy_anomaly_detection import menu

# Two files, because the run writes one and the menu the other, at any moment
LEFT_OUT = ".left_out_models.json"
STARTED = ".started_models.json"
_owned = False  # Whether this program runs the queue now. A trial or a second run leaves nothing out.


def _path(name: str) -> Path:
    return menu.LAST_RUN.with_name(name)


def _write(name: str, content: Any) -> None:
    path = _path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    new.write_text(json.dumps(content))
    os.replace(new, path)  # The other program never reads half a file


def left_out() -> set[str]:
    saved = menu._read_json(_path(LEFT_OUT))
    return {model for model in saved if isinstance(model, str)} if isinstance(saved, list) else set()


def leave_out(models: Iterable[str]) -> None:
    _write(LEFT_OUT, sorted(models))


def skipped() -> set[str]:
    """Return what the present run leaves out."""
    return left_out() if _owned else set()


def staying(models: Iterable[str]) -> list[str]:
    """Return the models that the present run does not leave out."""
    away = skipped()
    return [model for model in models if model not in away]


@contextmanager
def owned() -> Iterator[None]:
    """Let this program work on the queue."""
    global _owned
    _write(STARTED, {"process": os.getpid(), "models": []})
    _owned = True
    try:
        yield
    finally:
        _owned = False
        _path(STARTED).unlink(missing_ok=True)


def mark_started(model: str) -> None:
    saved = menu._read_json(_path(STARTED)) if _owned else None
    if isinstance(saved, dict) and model not in saved["models"]:
        _write(STARTED, {**saved, "models": [*saved["models"], model]})


def started() -> set[str] | None:
    """Return the models that the present run has begun, or None when it does not read the queue."""
    saved = menu._read_json(_path(STARTED))
    if not isinstance(saved, dict) or not Path(f"/proc/{saved.get('process')}").exists():
        return None
    return set(saved["models"])


def _tell(message: str) -> int:
    menu._select(message, [Choice("Back", "back")], page=True)
    return 0


def edit() -> int:
    """Choose which waiting models still run on this computer."""
    from energy_anomaly_detection import plan

    last = plan.last_settings()
    if not last:
        return _tell("There is no run with a queue yet.")
    settings, active = last
    begun = started() if active else set()
    if begun is None:
        return _tell("This run began with an older version. Stop and continue it, then its queue can change.")
    shown = plan.read_plan(menu.all_runs(), lambda run: plan.Score())
    unfinished = {cell.model for cell in shown.cells if cell.state != "finished"} if shown else set(settings.models)
    waiting = [model for model in settings.models if model in unfinished and model not in begun]
    if not waiting:
        return _tell("No model is waiting.")
    away = left_out()
    chosen = menu._checkbox("Waiting models that still run here", [
        Choice(model, model, checked=model not in away,
               description="Without a tick it is left out here, for example because it runs on another computer. Its saved results stay.")
        for model in waiting], empty=True)
    if chosen is None:
        return 0
    late = (started() or set()) if active else set()  # One may have begun while the question was open
    leave_out((away - set(waiting)) | {model for model in waiting if model not in chosen and model not in late})
    if missed := [model for model in waiting if model in late and model not in chosen]:
        return _tell(f"{', '.join(missed)} has just started, so it goes on.")
    if not active and (back := [model for model in chosen if model in away]):
        menu.save_last_run(settings, finished=False)  # Otherwise nothing offers to continue
        return _tell(f"To run {', '.join(back)}, choose Continue a stopped run.")
    return 0
