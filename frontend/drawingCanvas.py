"""Read-only display for strokes supplied as normalized touchpad coordinates."""

import math

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget


class DrawingCanvas(QWidget):
    """Render touchpad strokes; never interpret mouse clicks as drawing input."""

    drawingChanged = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)

        # Each inner list contains normalized QPointF coordinates (0.0 to 1.0).
        self.strokes = []
        self._stroke_open = False
        self.pen_width = 6

        self.setMinimumSize(480, 320)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def addNormalizedPoint(self, x, y):
        """Add a touchpad position. First point after endStroke starts a new line.

        Both x and y must already be normalized to the range [0.0, 1.0].
        Call this method from the Qt GUI thread (for example, via a Qt signal).
        """
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Touchpad coordinates must be finite numbers.")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("Touchpad coordinates must be between 0.0 and 1.0.")

        if not self._stroke_open:
            self.strokes.append([])
            self._stroke_open = True

        self.strokes[-1].append(QPointF(x, y))
        self.drawingChanged.emit(True)
        self.update()

    def endStroke(self):
        """Mark a finger lift so the next point starts a separate stroke."""
        self._stroke_open = False

    def clearCanvas(self):
        """Remove every stroke before beginning a new capture."""
        self.strokes.clear()
        self._stroke_open = False
        self.drawingChanged.emit(False)
        self.update()

    def hasDrawing(self):
        return any(self.strokes)

    def _drawStrokes(self, painter, width, height):
        """Map normalized positions into an inset area and render each stroke."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pen = QPen(QColor("#202020"))
        pen.setWidth(self.pen_width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        margin = max(self.pen_width / 2 + 2, min(width, height) * 0.03)
        usable_width = max(width - 2 * margin, 0)
        usable_height = max(height - 2 * margin, 0)

        def toPixels(point):
            return QPointF(
                margin + point.x() * usable_width,
                margin + point.y() * usable_height,
            )

        for stroke in self.strokes:
            if not stroke:
                continue
            if len(stroke) == 1:
                painter.drawPoint(toPixels(stroke[0]))
                continue

            path = QPainterPath(toPixels(stroke[0]))
            for point in stroke[1:]:
                path.lineTo(toPixels(point))
            painter.drawPath(path)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.white)
        self._drawStrokes(painter, self.width(), self.height())
        painter.end()

    def getImage(self):
        """Return the current sketch as a white-background QImage for Phase 2."""
        width, height = max(self.width(), 1), max(self.height(), 1)
        image = QImage(width, height, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)

        painter = QPainter(image)
        self._drawStrokes(painter, width, height)
        painter.end()
        return image
