"""Handwriting preview controlled by external touchpad and hotkey events."""

import argparse
import sys

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QMainWindow,
    QVBoxLayout,
    QWidget,
)

from .drawingCanvas import DrawingCanvas


class TouchpadWorker(QThread):
    """Run event-reader functions outside the GUI thread."""

    rawPoint = pyqtSignal(int, int)
    strokeEnded = pyqtSignal()
    boundsReady = pyqtSignal(object)
    inputError = pyqtSignal(str)

    def run(self):
        # Import touchpadInput functions here to avoid non-Linux import errors on launch
        from .touchpadInput import initTouchpad, grabAndDrawInput

        device = None
        try:
            device, bounds = initTouchpad()
            self.boundsReady.emit(bounds)
            grabAndDrawInput(
                device,
                self.rawPoint.emit,
                self.strokeEnded.emit,
                self.isInterruptionRequested,
            )
        except Exception as exc:
            self.inputError.emit(str(exc))
        finally:
            if device is not None:
                device.close()


class HandwritingWindow(QMainWindow):
    """Display touchpad strokes for the selected math or Greek mode.

    Hotkey and evdev listeners will call the public capture methods in later
    phases. This window does not read Linux devices or process mouse movement.
    """

    def __init__(self):
        super().__init__()
        self.capture_active = False
        self.category = None
        self.touchpad_worker = None
        self.touchpad_bounds = None

        self.setWindowTitle("Handwriting Input")
        self.resize(720, 490)
        self.setMinimumSize(560, 390)

        central_widget = QWidget()
        central_widget.setObjectName("centralWidget")
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        heading = QLabel("Handwriting Input")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        self.mode_label = QLabel("Waiting for shortcut")
        self.mode_label.setObjectName("modeLabel")
        layout.addWidget(self.mode_label)

        instructions = QLabel(
            "Touchpad movements appear below automatically. "
            "Lift your finger to begin another stroke."
        )
        instructions.setObjectName("instructions")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        frame = QFrame()
        frame.setObjectName("canvasFrame")
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(2, 2, 2, 2)

        self.canvas = DrawingCanvas()
        frame_layout.addWidget(self.canvas)
        layout.addWidget(frame, stretch=1)

        self.status_label = QLabel("Capture inactive")
        self.status_label.setObjectName("statusLabel")
        layout.addWidget(self.status_label)

        self.setStyleSheet("""
            QWidget#centralWidget { background-color: #f5f6f8; }
            QLabel#heading { font-size: 23px; font-weight: bold; color: #222222; }
            QLabel#modeLabel { font-size: 15px; font-weight: bold; color: #30343c; }
            QLabel#instructions, QLabel#statusLabel { color: #606773; }
            QFrame#canvasFrame {
                background-color: white;
                border: 1px solid #ccd1d9;
                border-radius: 7px;
            }
        """)

    def startTouchpad(self):
        """Start Linux input capture using existing reader."""
        if self.touchpad_worker is not None:
            return

        worker = TouchpadWorker(self)
        worker.boundsReady.connect(self.setTouchpadBounds)
        worker.rawPoint.connect(self.addRawTouchPoint)
        worker.strokeEnded.connect(self.endTouchStroke)
        worker.inputError.connect(self.onTouchpadError)
        worker.finished.connect(self.onTouchpadFinished)
        self.touchpad_worker = worker
        worker.start()

    def setTouchpadBounds(self, bounds):
        self.touchpad_bounds = bounds
        self.status_label.setText("Touchpad connected; capturing...")

    def addRawTouchPoint(self, raw_x, raw_y):
        """Normalize hardware ranges before passing points to the canvas."""
        if self.touchpad_bounds is None:
            return
        (min_x, max_x), (min_y, max_y) = self.touchpad_bounds
        if max_x == min_x or max_y == min_y:
            self.status_label.setText("Invalid touchpad coordinate bounds")
            return

        x = max(0.0, min(1.0, (raw_x - min_x) / (max_x - min_x)))
        y = max(0.0, min(1.0, (raw_y - min_y) / (max_y - min_y)))
        self.addTouchPoint(x, y)

    def stopTouchpad(self):
        if self.touchpad_worker is not None and self.touchpad_worker.isRunning():
            self.touchpad_worker.requestInterruption()
            self.touchpad_worker.wait()  # The reader checks at least every 0.1 s.

    def onTouchpadError(self, message):
        self.status_label.setText(f"Touchpad error: {message}")

    def onTouchpadFinished(self):
        self.touchpad_worker = None

    def closeEvent(self, event):
        self.stopTouchpad()
        super().closeEvent(event)

    def startCapture(self, category):
        """Show a fresh window for the category selected by the global keybind."""
        if category not in ("math", "greek"):
            raise ValueError("Category must be 'math' or 'greek'.")

        self.category = category
        self.capture_active = True
        self.canvas.clearCanvas()

        label = "Math Operators" if category == "math" else "Greek Characters"
        self.mode_label.setText(label)
        self.status_label.setText("Capturing touchpad input...")
        self.show()

    def addTouchPoint(self, x, y):
        """Receive a normalized touchpad position while capture is active."""
        if not self.capture_active:
            return
        self.canvas.addNormalizedPoint(x, y)
        self.status_label.setText("Sketch in progress...")

    def endTouchStroke(self):
        """Called on finger lift; the next touch begins a new stroke."""
        if self.capture_active:
            self.canvas.endStroke()

    def finishCapture(self):
        """Called when the keybind is released; return a QImage for Phase 2."""
        if not self.capture_active:
            return None

        self.capture_active = False
        self.canvas.endStroke()

        if not self.canvas.hasDrawing():
            self.status_label.setText("No touchpad drawing recorded")
            return None

        self.status_label.setText("Capture complete (classification added in Phase 3)")
        return self.canvas.getImage()

    def cancelCapture(self):
        """Stop capture and dismiss the preview without processing an image."""
        self.capture_active = False
        self.canvas.endStroke()
        self.canvas.clearCanvas()
        self.status_label.setText("Capture cancelled")
        self.hide()

        
def main():
    parser = argparse.ArgumentParser(description="Handwriting preview")
    parser.add_argument("--mode", choices=("math", "greek"), default="math")
    args = parser.parse_args()

    app = QApplication(sys.argv[:1])
    window = HandwritingWindow()

    window.startCapture(args.mode)
    window.startTouchpad()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
