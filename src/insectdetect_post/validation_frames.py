"""Full frame of a crop with its bounding boxes, for the validation GUI.

Source:   https://github.com/maxsitt/insect-detect-post
License:  GNU AGPLv3 (https://choosealicense.com/licenses/agpl-3.0/)
Author:   Maximilian Sittinger (https://github.com/maxsitt)
AI use:   Developed with AI coding assistance, reviewed by the author
Docs:     https://maxsitt.github.io/insect-detect-docs/

The full frame of a crop is the run's overlay ('images/overlays/<frame stem>_overlay.jpg') if the run saved
overlays, else the source frame below a chosen directory or the run's source directory (config snapshot).
Source frames get the overlay format drawn (box, label with confidence, track ID); the selected detection's
box is drawn thicker on both.

Classes:
    FoundFrame: Full frame of a crop (overlay or source frame).
    FrameLocator: Finds the full frame of a crop and remembers the indexed directories.
    FullFrameDialog: Modal dialog with the full frames of the shown crops, one at a time.

Functions:
    render_frame(): Read a full frame and draw its bounding boxes.
    ask_frame_directory(): Tell that a full frame was not found (or its search cancelled) and ask for a directory.
    open_full_frame(): Show the full frame of a crop in a modal dialog the size of the main window.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QEventLoop, QObject, QRectF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QKeySequence, QPainter, QPaintEvent, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from insectdetect_post.exceptions import FrameSearchCancelled
from insectdetect_post.image_processor import denormalize_boxes, draw_highlight, draw_overlays, read_image
from insectdetect_post.validation_run import ValidationRun, frame_stems, index_full_frames

# Create module-level logger
logger = logging.getLogger(__name__)

# Bounding box columns of the per-image rows
_BOX_COLUMNS = ["x_min", "y_min", "x_max", "y_max"]

# Delay (ms) before the indexing progress dialog shows, so quick walks show none
_INDEX_PROGRESS_DELAY_MS = 500


@dataclass
class FoundFrame:
    """Full frame of a crop (overlay or source frame).

    Attributes:
        path: Image file.
        is_overlay: The run's overlay (boxes drawn already), else a source frame.
    """
    path: Path
    is_overlay: bool


class _FrameIndexWorker(QObject):
    """Indexes the full frames below a directory in a background thread.

    Signals:
        finished(object): Frame path by stem, None if cancelled.
    """
    finished = Signal(object)

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self._directory = directory
        self._cancelled = False

    def cancel(self) -> None:
        """End the walk at the next directory."""
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        try:
            result = index_full_frames(self._directory, should_stop=lambda: self._cancelled)
        except Exception:
            logger.exception("Indexing the full frames below '%s' failed", self._directory)
            result = {}
        self.finished.emit(result)


def _index_directory(directory: Path, parent: QWidget | None) -> dict[str, Path] | None:
    """Index the full frames below a directory in a background thread, behind a cancellable progress dialog.

    Args:
        directory: Directory to index (subdirectories as well).
        parent: Parent of the progress dialog.

    Returns:
        Frame path by stem, None if cancelled.
    """
    progress = QProgressDialog(f"Searching the full frames in\n{directory}", "Cancel", 0, 0, parent)
    progress.setWindowTitle("Full frame")
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    # Shown by an own timer: the dialog's built-in one (4 s) ignores setMinimumDuration() for a busy range
    progress.reset()
    show_timer = QTimer()
    show_timer.setSingleShot(True)
    show_timer.timeout.connect(progress.show)
    show_timer.start(_INDEX_PROGRESS_DELAY_MS)
    thread = QThread()
    worker = _FrameIndexWorker(directory)
    worker.moveToThread(thread)
    result: dict[str, Any] = {}
    loop = QEventLoop()

    def on_finished(index: dict[str, Path] | None) -> None:
        result["index"] = index
        loop.quit()

    worker.finished.connect(on_finished, Qt.ConnectionType.QueuedConnection)
    progress.canceled.connect(worker.cancel, Qt.ConnectionType.DirectConnection)
    thread.started.connect(worker.run)
    thread.start()
    if "index" not in result:
        loop.exec()
    show_timer.stop()
    thread.quit()
    thread.wait()
    progress.canceled.disconnect()
    progress.hide()
    progress.deleteLater()
    worker.deleteLater()
    thread.deleteLater()
    if result.get("index") is None:
        logger.info("Search for full frames in '%s' cancelled", directory)
    return result.get("index")


@dataclass
class FrameLocator:
    """Finds the full frame of a crop and remembers the indexed directories.

    Looks for the run's overlay first, else for a source frame below the chosen directory, then below the run's
    source directory. Each directory is indexed once, in a background thread (see _index_directory()).

    Attributes:
        run: The open run.
        custom_dir: Directory chosen by the validator, searched before the run's source directory.
    """
    run: ValidationRun
    custom_dir: Path | None = None
    # Frame path by stem of each indexed directory (a cancelled indexing is not kept)
    _indexes: dict[Path, dict[str, Path]] = field(default_factory=dict, repr=False)

    @property
    def directories(self) -> list[Path]:
        """Directories searched for source frames, in order (chosen directory first)."""
        dirs = [d for d in (self.custom_dir, self.run.source_dir) if d is not None]
        return list(dict.fromkeys(dirs))

    @property
    def start_dir(self) -> Path | None:
        """Directory a directory dialog opens in: the chosen one, else the run's source directory."""
        return self.custom_dir or self.run.source_dir

    def locate(self, img: dict[str, Any], parent: QWidget | None = None, overlay: bool = True) -> FoundFrame | None:
        """Find the full frame of a crop.

        Args:
            img: Per-image row of the crop.
            parent: Parent of the indexing progress dialog.
            overlay: Return the run's overlay if it exists (else source frames only).

        Returns:
            The full frame, None if not found.

        Raises:
            FrameSearchCancelled: If the validator cancelled indexing a directory.
        """
        stems = frame_stems(img)
        if not stems:
            return None
        if overlay:
            for stem in stems:
                if (overlay_path := self.run.overlay_path(stem)) is not None:
                    return FoundFrame(overlay_path, is_overlay=True)
        for directory in self.directories:
            index = self._index(directory, parent)
            for stem in stems:
                if (path := index.get(stem)) is not None:
                    return FoundFrame(path, is_overlay=False)
        return None

    def _index(self, directory: Path, parent: QWidget | None) -> dict[str, Path]:
        """Return the full frames below a directory by stem (indexed once, a cancelled indexing is not kept)."""
        if directory not in self._indexes:
            index = _index_directory(directory, parent) if directory.is_dir() else {}
            if index is None:
                raise FrameSearchCancelled(str(directory))
            self._indexes[directory] = index
        return self._indexes[directory]


def render_frame(run: ValidationRun, found: FoundFrame, img: dict[str, Any]) -> QImage | None:
    """Read a full frame and draw its bounding boxes.

    On source frames, all boxes of the frame are drawn in the overlay format (overlays show them already);
    on both, the crop's box is drawn thicker.

    Args:
        run: The open run (detections of the frame).
        found: The full frame.
        img: Per-image row of the crop.

    Returns:
        Image, None if the file cannot be read.
    """
    frame = read_image(found.path)
    if frame is None:
        return None
    img_h, img_w = frame.shape[:2]
    if all(img.get(c) is not None for c in _BOX_COLUMNS):
        if not found.is_overlay:
            dets = run.frame_detections(str(img.get("device_id")), str(img.get("timestamp")))
            if not dets.is_empty() and set(_BOX_COLUMNS) <= set(dets.columns):
                dets = dets.drop_nulls(_BOX_COLUMNS)
                labels = dets["label"].to_list() if "label" in dets.columns else [""] * dets.height
                confs = dets["confidence"].to_list() if "confidence" in dets.columns else None
                boxes = denormalize_boxes(dets.select(_BOX_COLUMNS).to_numpy(), img_w, img_h)
                draw_overlays(frame, boxes, labels, confs, dets["track_id"].to_list())
        box = denormalize_boxes(np.array([[img[c] for c in _BOX_COLUMNS]]), img_w, img_h)[0]
        draw_highlight(frame, box)
    frame = np.ascontiguousarray(frame)
    return QImage(frame.data, img_w, img_h, frame.strides[0], QImage.Format.Format_BGR888).copy()


def _get_frame_directory(parent: QWidget | None, start: Path | None) -> Path | None:
    """Let the validator pick the directory with the full frames in a directory dialog.

    Returns:
        Chosen directory, None if cancelled.
    """
    chosen = QFileDialog.getExistingDirectory(parent, "Directory with the full frames",
                                              str(start) if start is not None else "")
    return Path(chosen) if chosen else None


def ask_frame_directory(
    parent: QWidget | None, searched: list[Path], start: Path | None, cancelled: bool = False
) -> Path | None:
    """Tell that a full frame was not found (or its search cancelled) and let the validator choose a directory.

    Args:
        parent: Parent widget.
        searched: Directories searched already (none: the run has no source directory).
        start: Directory the directory dialog opens in.
        cancelled: The validator cancelled the search (e.g. of a too large directory).

    Returns:
        Chosen directory, None if cancelled.
    """
    if cancelled:
        title, message = "Full frame search cancelled", "The search for the full frame of this crop was cancelled."
    else:
        where = ("in:\n" + "\n".join(str(d) for d in searched)) if searched else \
            "(the run's config snapshot names no source directory)."
        title, message = "Full frame not found", f"The full frame of this crop was not found {where}"
    box = QMessageBox(QMessageBox.Icon.Question, title,
                      f"{message}\n\n"
                      "Select the directory that contains the full frames (subdirectories are searched as well).",
                      QMessageBox.StandardButton.Cancel, parent)
    select_btn = box.addButton("Select directory...", QMessageBox.ButtonRole.AcceptRole)
    box.setDefaultButton(select_btn)
    box.exec()
    if box.clickedButton() is not select_btn:
        return None
    return _get_frame_directory(parent, start)


class _FrameCanvas(QWidget):
    """A full frame scaled to fit (aspect kept, smoothed), or a text placeholder."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._text = ""
        self.setMinimumSize(200, 200)

    def set_image(self, image: QImage) -> None:
        """Show an image."""
        self._image = image
        self._text = ""
        self.update()

    def set_text(self, text: str) -> None:
        """Show a text instead of an image."""
        self._image = None
        self._text = text
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        if self._image is None or self._image.isNull():
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._text)
        else:
            w, h = self._image.width(), self._image.height()
            scale = min(self.width() / w, self.height() / h)
            target = QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, self._image)
        painter.end()


class FullFrameDialog(QDialog):
    """Modal dialog with the full frames of the shown crops, one at a time, the crop's box highlighted.

    Left / Right (or Previous / Next) step through the crops, Home / End jump to the first / last,
    Esc, O or 'Close' close. A frame that is missing offers 'Select directory...'.
    """

    def __init__(
        self,
        locator: FrameLocator,
        rows: list[dict[str, Any]],
        index: int,
        caption: Callable[[dict[str, Any]], str],
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the dialog.

        Args:
            locator: Finds the full frames.
            rows: Shown crops in order (dicts with the per-image row as 'data').
            index: Crop to start at.
            caption: Returns the caption details of a crop row (time, prediction, ...).
            parent: Parent widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Full frame")
        self._locator = locator
        self._rows = rows
        self._caption = caption
        self.index = max(0, min(index, len(rows) - 1))
        layout = QVBoxLayout(self)
        self._canvas = _FrameCanvas()
        layout.addWidget(self._canvas, 1)
        self._caption_label = QLabel("")
        self._caption_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._caption_label.setWordWrap(True)  # a long caption must not widen the dialog beyond the window
        self._caption_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._caption_label)
        buttons = QHBoxLayout()
        self._prev_btn = QPushButton("◀  Previous")
        self._next_btn = QPushButton("Next  ▶")
        self._dir_btn = QPushButton("Select directory...")
        self._dir_btn.setToolTip("Search the full frames in another directory (subdirectories as well)")
        close_btn = QPushButton("Close")
        for btn in (self._prev_btn, self._next_btn, self._dir_btn, close_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # arrow keys step through the frames
            btn.setAutoDefault(False)
        self._prev_btn.clicked.connect(lambda: self._step(-1))
        self._next_btn.clicked.connect(lambda: self._step(1))
        self._dir_btn.clicked.connect(self._choose_directory)
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(self._prev_btn)
        buttons.addWidget(self._next_btn)
        buttons.addStretch(1)
        buttons.addWidget(self._dir_btn)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        for keys, handler in (("Left", lambda: self._step(-1)), ("Right", lambda: self._step(1)),
                              ("Home", lambda: self._go(0)), ("End", lambda: self._go(len(self._rows) - 1)),
                              ("O", self.accept)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(handler)

    def show_current(self) -> str:
        """Find and show the frame of the current crop.

        Returns:
            'found', 'missing' (not found or unreadable) or 'cancelled' (indexing a directory).
        """
        row = self._rows[self.index]
        img = row["data"]
        image: QImage | None = None
        found: FoundFrame | None = None
        cancelled = False
        try:
            found = self._locator.locate(img, self)
            image = render_frame(self._locator.run, found, img) if found is not None else None
            if image is None and found is not None and found.is_overlay:
                logger.warning("Overlay '%s' could not be read, searching the source frame", found.path)
                found = self._locator.locate(img, self, overlay=False)
                image = render_frame(self._locator.run, found, img) if found is not None else None
        except FrameSearchCancelled:
            cancelled = True
        details = self._caption(row)
        position = f"{self.index + 1} / {len(self._rows)}"
        if image is not None and found is not None:
            self._canvas.set_image(image)
            source = "overlay" if found.is_overlay else "source frame"
            self._caption_label.setText(f"{position}   ·   {found.path.name} ({source})   ·   {details}")
            self._caption_label.setToolTip(str(found.path))
        else:
            if cancelled:
                text = "The search for the full frame was cancelled."
            else:
                reason = "could not be read" if found is not None else "was not found"
                text = (f"The full frame of this crop {reason}.\n\n"
                        "Select the directory that contains the full frames.")
            self._canvas.set_text(text)
            self._caption_label.setText(f"{position}   ·   {details}")
            self._caption_label.setToolTip("")
        self._dir_btn.setVisible(image is None)
        self._prev_btn.setEnabled(self.index > 0)
        self._next_btn.setEnabled(self.index < len(self._rows) - 1)
        return "found" if image is not None else "cancelled" if cancelled else "missing"

    def _go(self, index: int) -> None:
        """Show the frame of a crop."""
        index = max(0, min(index, len(self._rows) - 1))
        if index != self.index:
            self.index = index
            self.show_current()

    def _step(self, delta: int) -> None:
        """Show the frame of the next or previous crop."""
        self._go(self.index + delta)

    def _choose_directory(self) -> None:
        """Let the validator choose the directory with the full frames, then search the current frame there."""
        chosen = _get_frame_directory(self, self._locator.start_dir)
        if chosen is not None:
            self._locator.custom_dir = chosen
            self.show_current()


def open_full_frame(
    locator: FrameLocator,
    rows: list[dict[str, Any]],
    index: int,
    caption: Callable[[dict[str, Any]], str],
    parent: QWidget,
) -> int | None:
    """Show the full frame of a crop in a modal dialog the size of the main window.

    If the frame is not found or its search was cancelled, asks for a directory to search (again after each miss)
    until found or the question is cancelled.

    Args:
        locator: Finds the full frames ('custom_dir' is updated to a chosen directory).
        rows: Shown crops in order (dicts with the per-image row as 'data').
        index: Crop to start at.
        caption: Returns the caption details of a crop row (time, prediction, ...).
        parent: Parent widget (its window sets the dialog size).

    Returns:
        Crop shown last, None if the dialog was not opened.
    """
    if not rows:
        return None
    dialog = FullFrameDialog(locator, rows, index, caption, parent)
    while (state := dialog.show_current()) != "found":
        chosen = ask_frame_directory(parent, locator.directories, locator.start_dir, cancelled=state == "cancelled")
        if chosen is None:
            dialog.deleteLater()
            return None
        locator.custom_dir = chosen
    window = parent.window()
    if window.isMaximized():
        dialog.setWindowState(Qt.WindowState.WindowMaximized)
    else:
        dialog.setGeometry(window.geometry())
    dialog.exec()
    shown = dialog.index
    dialog.deleteLater()
    return shown
