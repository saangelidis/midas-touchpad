"""Read-only drawing surface for normalized touchpad coordinates."""

import math

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget

import numpy as np
import torch
import torch.nn.functional as F

class DrawingCanvas(QWidget): 
    """Render touchpad strokes without interpreting mouse events as drawing."""

    drawingChanged = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.strokes = []
        self._stroke_open = False
        self.pen_width = 6

        self.setMinimumSize(420, 260)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def addNormalizedPoint(self, x : float, y : float):
        """Append a touchpad point in [0, 1] to the current stroke."""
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
        """End the current finger stroke without connecting it to the next."""
        self._stroke_open = False

    def clearCanvas(self):
        self.strokes.clear()
        self._stroke_open = False
        self.drawingChanged.emit(False)
        self.update()

    def hasDrawing(self):
        return any(self.strokes)

    def _drawStrokes(self, painter : QPainter, width : int, height : int, ink=None):
        """Draw strokes with `ink` (a color or gradient); default is near-black."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pen = QPen(QColor("#111111"))
        if ink is not None:
            pen.setBrush(ink)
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
        painter.fillRect(self.rect(), QColor("#fffdf6"))

        # Gold ink on screen only; getImage() still renders black-on-white for the model.
        gold = QLinearGradient(0, 0, self.width(), self.height())
        gold.setColorAt(0.0, QColor("#a8740c"))
        gold.setColorAt(0.35, QColor("#e8c04a"))
        gold.setColorAt(0.65, QColor("#c4911b"))
        gold.setColorAt(1.0, QColor("#8a5f08"))
        self._drawStrokes(painter, self.width(), self.height(), ink=gold)
        painter.end()

    def getImage(self):
        """Return the rendered sketch as a white-background QImage."""
        width, height = max(self.width(), 1), max(self.height(), 1)
        image = QImage(width, height, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)

        painter = QPainter(image)
        self._drawStrokes(painter, width, height)
        painter.end()
        return image
    
    def QImageToTensor(self, image : QImage, targetSize=32, margin=1, inkThreshold=200,
                       strokeWidthAtTarget=2.0, binarize=True):
        """Convert a rendered sketch to a 1x32x32 float tensor shaped like HASYv2.

        Output convention matches classifier.buildDataset: white background = 1.0,
        black ink = 0.0, values in [0, 1].

        Steps: grayscale -> thicken strokes so they survive downscaling ->
        crop to the ink bounding box -> pad to a square (+ small margin) ->
        downsample to targetSize -> optionally binarize (HASYv2 is pure black/white).
        """
        # 1. Convert the rendered sketch to grayscale
        gray = image.convertToFormat(QImage.Format.Format_Grayscale8)
        w, h = gray.width(), gray.height()
        ptr = gray.constBits()
        ptr.setsize(h * gray.bytesPerLine())
        imageArray = np.frombuffer(ptr, np.uint8).reshape((h, gray.bytesPerLine()))
        imageArray = imageArray[:, :w]  # remove Qt's row-alignment padding

        img = torch.from_numpy(imageArray.copy()).float().div(255.0).view(1, 1, h, w)
        thresh = inkThreshold / 255.0  # strokes are #111111 (~0.07), not exactly 0

        def inkBox(t : torch.Tensor):
            coords = torch.nonzero(t[0, 0] < thresh, as_tuple=False)
            if coords.numel() == 0:
                return None
            y0, x0 = coords.min(dim=0).values.tolist()
            y1, x1 = coords.max(dim=0).values.tolist()
            return y0, x0, y1, x1

        box = inkBox(img)
        if box is None:
            return torch.ones(1, targetSize, targetSize)

        inner = max(targetSize - 2 * margin, 1)

        # 2. Thicken strokes. A 6 px pen on a ~300 px symbol becomes <1 px at 32x32
        #    and fades to grey. Grow the ink so it lands at ~strokeWidthAtTarget px.
        y0, x0, y1, x1 = box
        scale = max(y1 - y0 + 1, x1 - x0 + 1) / inner
        radius = int(round((strokeWidthAtTarget * scale - self.pen_width) / 2))
        if radius > 0:
            ink = F.max_pool2d(1.0 - img, kernel_size=2 * radius + 1,
                               stride=1, padding=radius)
            img = 1.0 - ink
            y0, x0, y1, x1 = inkBox(img)

        # 3. Crop to the ink bounding box
        img = img[:, :, y0:y1 + 1, x0:x1 + 1]

        # 4. Pad the shorter side to make it square, plus a margin, with white
        _, _, ch, cw = img.shape
        side = max(ch, cw)
        marginPx = int(round(margin * side / inner))
        top = (side - ch) // 2 + marginPx
        bottom = side - ch - (side - ch) // 2 + marginPx
        left = (side - cw) // 2 + marginPx
        right = side - cw - (side - cw) // 2 + marginPx
        img = F.pad(img, (left, right, top, bottom), value=1.0)

        # 5. Downsample to targetSize x targetSize
        out = F.interpolate(img, size=(targetSize, targetSize), mode="bilinear",
                            align_corners=False, antialias=True)

        # 6. HASYv2 images are black/white only, so match that
        if binarize:
            out = (out >= 0.5).float()

        return out.squeeze(0)  # 1 x targetSize x targetSize

    @staticmethod
    def saveTensorAsPng(tensor : torch.Tensor, path : str):
        """Save a 1xHxW [0,1] tensor as a PNG so you can compare it with HASYv2 images."""
        t = tensor.detach().cpu()
        h, w = t.shape[-2], t.shape[-1]
        arr = (t.reshape(h, w).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        data = np.ascontiguousarray(arr).tobytes()
        QImage(data, w, h, w, QImage.Format.Format_Grayscale8).copy().save(path)