from __future__ import annotations

import os
from pathlib import Path

from rich.cells import cell_len
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label
from textual.widgets.input import Selection

EXPORT_BAR_HEIGHT = 3


def _describe(target: Path) -> str:
    return (
        f"{'Overwrites' if os.path.exists(target) else 'Saves to'} {target.name} in {target.parent}"
    )


class ExportDialog(ModalScreen["Path | None"]):
    """Ask for the export file name. Dismisses with the path, or None if cancelled.

    A slim bar at the bottom, so the export preview above it stays visible.
    """

    CSS = f"""
    ExportDialog {{
        align: center bottom;
        background: transparent;
    }}
    #export-bar {{
        height: {EXPORT_BAR_HEIGHT};
        padding: 0 1;
        border-top: solid $primary;
        background: $surface;
    }}
    #export-bar Horizontal {{
        height: 1;
    }}
    #export-name, #export-name:focus {{
        max-width: 60%;
        height: 1;
        padding: 0;
        border: none;
    }}
    #export-keys {{
        width: 1fr;
        text-align: right;
    }}
    #export-target {{
        width: 100%;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        color: $text-muted;
    }}
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, default: Path) -> None:
        super().__init__()
        self._default = default

    def compose(self) -> ComposeResult:
        with Vertical(id="export-bar"):
            with Horizontal():
                yield Label("Export ")
                yield Input(self._default.stem, select_on_focus=False, id="export-name")
                yield Label(self._default.suffix, id="export-extension")
                yield Label("Enter: save  Esc: cancel", id="export-keys")
            yield Label(_describe(self._default), id="export-target", markup=False)

    def on_mount(self) -> None:
        self._fit_name()
        # Typing replaces the suggested name.
        self.query_one(Input).selection = Selection(0, len(self._default.stem))

    def _fit_name(self) -> None:
        """Keep the extension right after the name, leaving one cell for the cursor."""
        name = self.query_one(Input)
        name.styles.width = cell_len(name.value) + 1

    def _target(self) -> Path:
        """Path for the typed name, relative to the default folder."""
        name = os.path.expanduser(self.query_one(Input).value.strip())
        path = self._default.parent / name
        if path.suffix.lower() == self._default.suffix:  # typed anyway: don't double it
            return path
        return Path(f"{path}{self._default.suffix}")

    def on_input_changed(self) -> None:
        self._fit_name()
        self.query_one("#export-target", Label).update(_describe(self._target()))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.value.strip():
            self.dismiss(self._target())

    def action_cancel(self) -> None:
        self.dismiss(None)
