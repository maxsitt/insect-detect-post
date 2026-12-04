"""Full frame of a crop with its bounding boxes, for the validation GUI.

Source:   https://github.com/maxsitt/insect-detect-post
License:  GNU AGPLv3 (https://choosealicense.com/licenses/agpl-3.0/)
Author:   Maximilian Sittinger (https://github.com/maxsitt)
AI use:   Developed with AI coding assistance, reviewed by the author
Docs:     https://maxsitt.github.io/insect-detect-docs/

The full frame of a crop is the run's overlay ('images/overlays/<frame stem>_overlay.jpg') if the run saved
overlays, else the source image below a chosen directory or the run's source directory (config snapshot).
Source images get the overlay format drawn (box, label with confidence, track ID); the selected detection's
box is drawn thicker on both.

Classes:
    FoundFrame: Full frame of a crop (overlay or source image).
    FrameLocator: Finds the full frame of a crop and remembers the indexed directories.
    FullFrameDialog: Modal dialog with the full frames of the shown crops, one at a time.

Functions:
    render_frame(): Read a full frame and draw its bounding boxes.
    ask_frame_directory(): Tell that a full frame was not found (or its search cancelled) and ask for a directory.
    open_full_frame(): Show the full frame of a crop in a modal dialog the size of the main window.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QEventLoop, QObject, QPointF, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import (
    QImage,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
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

from insectdetect_post.constants import VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS, VALIDATION_PLAYBACK_INTERVALS_MS
from insectdetect_post.exceptions import FrameSearchCancelled
from insectdetect_post.image_processor import denormalize_boxes, draw_highlight, draw_overlays, read_image
from insectdetect_post.validation_run import ValidationRun, frame_stems, index_full_frames
from insectdetect_post.validation_widgets import FIT, CompactButton

# Create module-level logger
logger = logging.getLogger(__name__)

# Zoom steps of the full frame: reduced with smoothing below 1:1, whole factors (pixel blocks) above
_ZOOM_STEPS = (1 / 8, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 1, 2, 3, 4, 6, 8)

# Bounding box columns of the per-image rows
_BOX_COLUMNS = ["x_min", "y_min", "x_max", "y_max"]

# Delay (ms) before the indexing progress dialog shows, so quick walks show none
_INDEX_PROGRESS_DELAY_MS = 500


@dataclass
class FoundFrame:
    """Full frame of a crop (overlay or source image).

    Attributes:
        path: Image file.
        is_overlay: The run's overlay (boxes drawn already), else a source image.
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

    Looks for the run's overlay first, else for a source image below the chosen directory, then below the run's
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
        """Directories searched for source images, in order (chosen directory first)."""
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
            overlay: Return the run's overlay if it exists (else source images only).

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

    On source images, all boxes of the frame are drawn in the overlay format (overlays show them already);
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
    """A full frame with zoom and pan, or a text placeholder.

    The zoom is FIT or one of _ZOOM_STEPS, in physical screen pixels per image pixel (1 is 1:1 on scaled
    displays too). Below 1:1 the frame is reduced with smoothing, from 1:1 up every image pixel is a block of
    whole screen pixels. FIT reduces a large frame to the view and magnifies a small one by the largest whole
    factor that fits. A new image keeps the zoom and the pan position.

    Ctrl+wheel zooms toward the mouse pointer, the plain wheel emits 'navigate', dragging pans a frame larger
    than the view, a double-click switches between FIT and 1:1 at the clicked point.

    Signals:
        zoom_changed(): The zoom or the scale it resolves to changed.
        navigate(int): +1 / -1 for the next / previous frame (plain wheel).
    """
    zoom_changed = Signal()
    navigate = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._text = ""
        self._zoom: float | str = FIT
        self._scale = 1.0  # physical pixels per image pixel (FIT resolved)
        self._offset = QPointF()  # top-left corner of the frame in physical pixels of the canvas
        self._reduced: QImage | None = None  # frame reduced to a scale below 1, cached for panning
        self._drag: tuple[QPointF, QPointF] | None = None  # mouse position and offset at the press
        self.setMinimumSize(200, 200)

    @property
    def has_image(self) -> bool:
        """Whether an image is shown (not a text)."""
        return self._image is not None

    @property
    def zoom(self) -> float | str:
        """Zoom set (FIT or one of _ZOOM_STEPS)."""
        return self._zoom

    @property
    def scale(self) -> float:
        """Physical screen pixels per image pixel (FIT resolved)."""
        return self._scale

    def zoom_text(self) -> str:
        """Return the zoom for display, e.g. 'Fit · 44 %', '1:1' or '4×'."""
        s = self._scale
        text = "1:1" if s == 1 else f"{int(s)}×" if s > 1 else f"{int(s * 100 + 0.5)} %"
        return f"Fit · {text}" if self._zoom == FIT else text

    def set_image(self, image: QImage) -> None:
        """Show an image at the current zoom and pan position."""
        self._image = image.convertToFormat(QImage.Format.Format_RGB32)  # fast to draw
        self._text = ""
        self._reduced = None
        self._apply_zoom(None)

    def set_text(self, text: str) -> None:
        """Show a text instead of an image (the zoom is kept for the next image)."""
        self._image = None
        self._text = text
        self._reduced = None
        self._drag = None
        self.unsetCursor()
        self.update()
        self.zoom_changed.emit()

    def set_zoom(self, zoom: float | str, anchor: QPointF | None = None) -> None:
        """Set the zoom (FIT or one of _ZOOM_STEPS).

        Args:
            zoom: New zoom.
            anchor: Point (logical canvas coordinates) that stays in place, None for the center.
        """
        self._zoom = zoom if zoom == FIT or zoom in _ZOOM_STEPS else FIT
        self._apply_zoom(anchor)

    def zoom_step(self, delta: int, anchor: QPointF | None = None) -> None:
        """Zoom to the next larger (delta > 0) or smaller step than the shown scale, if there is one."""
        if self._image is None:
            return
        if delta > 0:
            larger = [z for z in _ZOOM_STEPS if z > self._scale * (1 + 1e-9)]
            if larger:
                self.set_zoom(larger[0], anchor)
        else:
            smaller = [z for z in _ZOOM_STEPS if z < self._scale * (1 - 1e-9)]
            if smaller:
                self.set_zoom(smaller[-1], anchor)

    def _apply_zoom(self, anchor: QPointF | None) -> None:
        """Resolve the zoom for the image and the view size, zooming around 'anchor' (logical, None: center)."""
        if self._image is None:
            self.zoom_changed.emit()
            return
        dpr = self.devicePixelRatioF()
        view_w, view_h = self._view_size()
        center = QPointF(view_w / 2, view_h / 2)
        point = QPointF(anchor.x() * dpr, anchor.y() * dpr) if anchor is not None else center
        scale = self._fit_scale() if self._zoom == FIT else float(self._zoom)
        if scale != self._scale:
            image_point = (point - self._offset) / self._scale
            self._offset = point - image_point * scale
            self._scale = scale
            self._reduced = None
        self._clamp()
        self.update()
        self.zoom_changed.emit()

    def _view_size(self) -> tuple[float, float]:
        """Return the canvas size in physical pixels."""
        dpr = self.devicePixelRatioF()
        return self.width() * dpr, self.height() * dpr

    def _shown_size(self) -> tuple[int, int]:
        """Return the size of the shown frame in physical pixels."""
        assert self._image is not None
        return (max(1, round(self._image.width() * self._scale)),
                max(1, round(self._image.height() * self._scale)))

    def _fit_scale(self) -> float:
        """Return the scale that fits the frame into the view (whole factors when magnified)."""
        assert self._image is not None
        view_w, view_h = self._view_size()
        scale = min(view_w / self._image.width(), view_h / self._image.height())
        return max((z for z in _ZOOM_STEPS if 1 <= z <= scale), default=scale)

    def _clamp(self) -> None:
        """Keep a frame larger than the view inside it and center a smaller one, on whole physical pixels."""
        shown_w, shown_h = self._shown_size()
        view_w, view_h = self._view_size()

        def axis(offset: float, shown: int, view: float) -> int:
            return round((view - shown) / 2 if shown <= view else min(0.0, max(view - shown, offset)))

        self._offset = QPointF(axis(self._offset.x(), shown_w, view_w), axis(self._offset.y(), shown_h, view_h))
        if self._drag is None:
            if self._pannable():
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.unsetCursor()

    def _pannable(self) -> bool:
        """Return whether the shown frame is larger than the view."""
        if self._image is None:
            return False
        shown_w, shown_h = self._shown_size()
        view_w, view_h = self._view_size()
        return shown_w > view_w or shown_h > view_h

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        if self._image is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._text)
            painter.end()
            return
        # Paint in physical pixels with the canvas origin on a whole pixel, so nothing is resampled on scaled displays
        dpr = self.devicePixelRatioF()
        painter.scale(1 / dpr, 1 / dpr)
        origin = painter.deviceTransform().map(QPointF(0, 0))
        painter.translate(round(origin.x()) - origin.x(), round(origin.y()) - origin.y())
        x, y = int(self._offset.x()), int(self._offset.y())
        if self._scale < 1:
            if self._reduced is None:
                shown_w, shown_h = self._shown_size()
                self._reduced = self._image.scaled(shown_w, shown_h, Qt.AspectRatioMode.IgnoreAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation)
            painter.drawImage(QPointF(x, y), self._reduced)
        else:
            # Only the visible part, each image pixel replicated to a block of n x n physical pixels
            n = int(self._scale)
            view_w, view_h = self._view_size()
            x0, y0 = max(0, -x // n), max(0, -y // n)
            x1 = min(self._image.width(), math.ceil((view_w - x) / n))
            y1 = min(self._image.height(), math.ceil((view_h - y) / n))
            if x1 > x0 and y1 > y0:
                part = self._image.copy(x0, y0, x1 - x0, y1 - y0)
                if n > 1:
                    part = part.scaled(part.width() * n, part.height() * n, Qt.AspectRatioMode.IgnoreAspectRatio,
                                       Qt.TransformationMode.FastTransformation)
                painter.drawImage(QPointF(x + x0 * n, y + y0 * n), part)
        painter.end()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._image is not None:
            self._apply_zoom(None)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.zoom_step(1 if delta > 0 else -1, event.position())
            else:
                self.navigate.emit(1 if delta < 0 else -1)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pannable():
            dpr = self.devicePixelRatioF()
            self._drag = (event.position() * dpr, QPointF(self._offset))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None:
            start, offset = self._drag
            self._offset = offset + event.position() * self.devicePixelRatioF() - start
            self._clamp()
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag is not None:
            self._drag = None
            self._clamp()  # restores the open hand
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._image is not None:
            self._drag = None
            self.set_zoom(1 if self._zoom == FIT else FIT, event.position())
        event.accept()


class FullFrameDialog(QDialog):
    """Modal dialog with the full frames of the shown crops, one at a time, the crop's box highlighted.

    Left / Right (or Previous / Next, the mouse wheel) step through the crops, Home / End jump to the first / last,
    Esc, O or 'Close' close. A frame that is missing offers 'Select directory...'. Ctrl+wheel, + / - or the
    buttons zoom, Ctrl+9 / 'Fit' fits the frame, Ctrl+0 / '1:1' shows one image pixel per screen pixel; the zoom
    is kept when stepping (see _FrameCanvas). Space or 'Play' plays the frames once at the selected interval,
    as the crop playback of the main window.

    Signals:
        play_interval_changed(int): The validator chose another playback interval (ms).
    """
    play_interval_changed = Signal(int)

    def __init__(
        self,
        locator: FrameLocator,
        rows: list[dict[str, Any]],
        index: int,
        caption: Callable[[dict[str, Any]], str],
        parent: QWidget | None = None,
        play_interval_ms: int = VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS,
    ) -> None:
        """Initialize the dialog.

        Args:
            locator: Finds the full frames.
            rows: Shown crops in order (dicts with the per-image row as 'data').
            index: Crop to start at.
            caption: Returns the caption details of a crop row (time, prediction, ...).
            parent: Parent widget.
            play_interval_ms: Playback interval (one of VALIDATION_PLAYBACK_INTERVALS_MS).
        """
        super().__init__(parent)
        self.setWindowTitle("Full frame")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self._locator = locator
        self._rows = rows
        self._caption = caption
        self.index = max(0, min(index, len(rows) - 1))
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._play_step)
        layout = QVBoxLayout(self)
        self._canvas = _FrameCanvas()
        self._canvas.navigate.connect(self._step)
        self._canvas.zoom_changed.connect(self._show_zoom)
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
        self._zoom_out_btn = CompactButton("−")
        self._zoom_out_btn.setToolTip("Zoom out (- or Ctrl+wheel)")
        self._zoom_label = QLabel("")
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._zoom_label.setMinimumWidth(self.fontMetrics().horizontalAdvance("Fit · 100 %  "))
        self._zoom_in_btn = CompactButton("+")
        self._zoom_in_btn.setToolTip("Zoom in (+ or Ctrl+wheel, toward the mouse pointer); drag to move the frame")
        self._fit_btn = CompactButton("Fit")
        self._fit_btn.setCheckable(True)
        self._fit_btn.setToolTip("Whole frame in the view (Ctrl+9, or double-click)")
        self._original_btn = CompactButton("1:1")
        self._original_btn.setCheckable(True)
        self._original_btn.setToolTip("One image pixel per screen pixel (Ctrl+0, or double-click)")
        self._zoom_buttons = (self._zoom_out_btn, self._zoom_in_btn, self._fit_btn, self._original_btn)
        self._play_btn = CompactButton("▶ Play", "❚❚ Pause")
        self._play_btn.setCheckable(True)
        self._play_btn.setEnabled(len(rows) > 1)
        self._play_btn.setToolTip("Play the frames once at the selected interval (Space)")
        self._play_btn.toggled.connect(self._on_play_toggled)
        self._play_interval = QComboBox()
        for ms in VALIDATION_PLAYBACK_INTERVALS_MS:
            self._play_interval.addItem(f"{ms / 1000:g} s", ms)
        self._play_interval.setCurrentIndex(max(self._play_interval.findData(play_interval_ms), 0))
        self._play_interval.setToolTip("Time between frames during playback")
        self._play_interval.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # arrow keys step through the frames
        self._play_interval.currentIndexChanged.connect(self._on_play_interval_changed)
        for btn in (self._prev_btn, self._next_btn, self._play_btn, *self._zoom_buttons, self._dir_btn, close_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # arrow keys step through the frames
            btn.setAutoDefault(False)
        self._prev_btn.clicked.connect(lambda: self._step(-1))
        self._next_btn.clicked.connect(lambda: self._step(1))
        self._zoom_out_btn.clicked.connect(lambda: self._canvas.zoom_step(-1))
        self._zoom_in_btn.clicked.connect(lambda: self._canvas.zoom_step(1))
        self._fit_btn.clicked.connect(lambda: self._canvas.set_zoom(FIT))
        self._original_btn.clicked.connect(lambda: self._canvas.set_zoom(1))
        self._dir_btn.clicked.connect(self._choose_directory)
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(self._prev_btn)
        buttons.addWidget(self._next_btn)
        buttons.addWidget(self._play_btn)
        buttons.addWidget(self._play_interval)
        buttons.addStretch(1)
        for widget in (self._zoom_out_btn, self._zoom_label, self._zoom_in_btn, self._fit_btn, self._original_btn):
            buttons.addWidget(widget)
        buttons.addStretch(1)
        buttons.addWidget(self._dir_btn)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)
        for keys, handler in (("Left", lambda: self._step(-1)), ("Right", lambda: self._step(1)),
                              ("Home", lambda: self._go(0)), ("End", lambda: self._go(len(self._rows) - 1)),
                              ("Ctrl+0", lambda: self._canvas.set_zoom(1)),
                              ("Ctrl+9", lambda: self._canvas.set_zoom(FIT)), ("Space", self._play_btn.toggle),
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
                logger.warning("Overlay '%s' could not be read, searching the source image", found.path)
                found = self._locator.locate(img, self, overlay=False)
                image = render_frame(self._locator.run, found, img) if found is not None else None
        except FrameSearchCancelled:
            cancelled = True
        details = self._caption(row)
        position = f"{self.index + 1} / {len(self._rows)}"
        if image is not None and found is not None:
            self._canvas.set_image(image)
            source = "overlay" if found.is_overlay else "source image"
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
        for btn in self._zoom_buttons:
            btn.setEnabled(image is not None)
        self._prev_btn.setEnabled(self.index > 0)
        self._next_btn.setEnabled(self.index < len(self._rows) - 1)
        return "found" if image is not None else "cancelled" if cancelled else "missing"

    def _show_zoom(self) -> None:
        """Show the canvas zoom in the label and the Fit / 1:1 buttons."""
        zoom = self._canvas.zoom
        self._zoom_label.setText(self._canvas.zoom_text() if self._canvas.has_image else "")
        self._fit_btn.setChecked(zoom == FIT)
        self._original_btn.setChecked(zoom == 1)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # Keys, not shortcuts: '+' on the number pad differs from '+' by the keypad modifier
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._canvas.zoom_step(1)
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            self._canvas.zoom_step(-1)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def _on_play_toggled(self, checked: bool) -> None:
        """Start the playback (from the first frame if on the last), or stop it."""
        if checked:
            if len(self._rows) < 2:
                self._play_btn.setChecked(False)
                return
            if self.index >= len(self._rows) - 1:
                self._go(0)
            self._play_timer.start(int(self._play_interval.currentData()))
            self._play_btn.setText("❚❚ Pause")
        else:
            self._play_timer.stop()
            self._play_btn.setText("▶ Play")

    def _play_step(self) -> None:
        """Show the next frame; after the last, rewind to the first and stop (one pass)."""
        if self.index + 1 >= len(self._rows):
            self._go(0)
            self._play_btn.setChecked(False)
        else:
            self._step(1)

    def _on_play_interval_changed(self, _index: int) -> None:
        """Apply a changed playback interval and report it."""
        ms = int(self._play_interval.currentData())
        if self._play_timer.isActive():
            self._play_timer.start(ms)
        self.play_interval_changed.emit(ms)

    def done(self, result: int) -> None:
        self._play_btn.setChecked(False)  # stops the playback
        super().done(result)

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
    play_interval_ms: int = VALIDATION_PLAYBACK_INTERVAL_DEFAULT_MS,
    on_play_interval: Callable[[int], None] | None = None,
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
        play_interval_ms: Playback interval (ms) the dialog starts with.
        on_play_interval: Called with the new interval (ms) when the validator changes it in the dialog.

    Returns:
        Crop shown last, None if the dialog was not opened.
    """
    if not rows:
        return None
    dialog = FullFrameDialog(locator, rows, index, caption, parent, play_interval_ms)
    if on_play_interval is not None:
        dialog.play_interval_changed.connect(on_play_interval)
    while (state := dialog.show_current()) != "found":
        chosen = ask_frame_directory(parent, locator.directories, locator.start_dir, cancelled=state == "cancelled")
        if chosen is None:
            dialog.deleteLater()
            return None
        locator.custom_dir = chosen
    window = parent.window()
    if window.isMaximized():
        dialog.setGeometry(window.normalGeometry())
        dialog.setWindowState(Qt.WindowState.WindowMaximized)
    else:
        dialog.setGeometry(window.geometry())
    dialog.exec()
    shown = dialog.index
    dialog.deleteLater()
    return shown
