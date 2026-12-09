""""Handwriting GUI: touchpad input is active only during a sketch hold."""

import argparse
import sys
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from characterMaps import CharMap
from inference import predict, sendToKeyboard
from .drawingCanvas import DrawingCanvas


class TouchpadWorker(QThread):
    """Keep the existing Linux evdev reader off the GUI thread."""

    rawPoint = pyqtSignal(int, int)
    strokeEnded = pyqtSignal()
    boundsReady = pyqtSignal(object)
    inputError = pyqtSignal(str)

    def run(self):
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

class KeyboardWorker(QThread):
    toggleRequested = pyqtSignal()
    sketchStarted = pyqtSignal()
    sketchEnded = pyqtSignal()
    inputError = pyqtSignal(str)

    def run(self):
        from .keyboardInput import initKeyboard, readKeyboardInput

        keyboard = None

        try:
            keyboard = initKeyboard()

            readKeyboardInput(
                keyboard,
                self.toggleRequested.emit,
                self.sketchStarted.emit,
                self.sketchEnded.emit,
                self.isInterruptionRequested
            )

        except Exception as exc:
            self.inputError.emit(str(exc))

        finally:
            if keyboard is not None:
                keyboard.close()


class ClassifyWorker(QThread):
    """Run the model and keyOut off the GUI thread (keyOut sleeps ~3 s)."""

    predicted = pyqtSignal(str)
    typed = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, tensor, category, parent=None):
        super().__init__(parent)
        self.tensor = tensor
        self.category = category

    def run(self):
        try:
            latex = predict(self.tensor, self.category)
            self.predicted.emit(latex)
            sendToKeyboard(latex, self.category)
            self.typed.emit(latex)
        except Exception as exc:
            self.failed.emit(str(exc))


class HandwritingWindow(QMainWindow):
    """Display handwritten strokes, choose a model, and edit output text."""

    # Emits the 1x32x32 model input tensor and the selected category.
    imageReady = pyqtSignal(object, str)

    def __init__(self, save_input_path=None):
        super().__init__()

        self.classify_worker = None
        self.save_input_path = save_input_path
        self.category = "math"
        self.capture_active = False
        self.touchpad_worker = None
        self.touchpad_bounds = None
        self.keyboard_worker = None
        self.setWindowTitle("Midas Touchpad")
        self.resize(860, 680)
        self.setMinimumSize(670, 570)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)

        title = QLabel("✦ Midas Touchpad")
        title.setObjectName("title")
        layout.addWidget(title)

        instructions = QLabel(
            "Hold Ctrl+Shift+B to sketch on your touchpad. Release to use the controls."
        )
        instructions.setObjectName("muted")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        self.status_label = QLabel("Ready to sketch")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        # The canvas is a display only. Touchpad coordinates arrive via Qt signals.
        canvas_frame = QFrame()
        canvas_frame.setObjectName("canvasFrame")
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(1, 1, 1, 1)
        self.canvas = DrawingCanvas()
        canvas_layout.addWidget(self.canvas)
        layout.addWidget(canvas_frame, stretch=1)

        # Exclusive two-position Math/Greek mode switch.
        control_row = QHBoxLayout()
        control_row.setSpacing(8)

        mode_label = QLabel("Mode")
        mode_label.setObjectName("fieldLabel")
        control_row.addWidget(mode_label)
        control_row.addSpacing(4)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)

        self.math_button = QPushButton("Math")
        self.math_button.setObjectName("modeButton")
        self.math_button.setCheckable(True)
        self.math_button.setChecked(True)
        self.math_button.setFixedWidth(95)
        self.mode_group.addButton(self.math_button)
        self.math_button.clicked.connect(lambda: self.setMode("math"))
        control_row.addWidget(self.math_button)

        self.greek_button = QPushButton("Greek")
        self.greek_button.setObjectName("modeButton")
        self.greek_button.setCheckable(True)
        self.greek_button.setFixedWidth(95)
        self.mode_group.addButton(self.greek_button)
        self.greek_button.clicked.connect(lambda: self.setMode("greek"))
        control_row.addWidget(self.greek_button)

        control_row.addStretch()

        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("outlineButton")
        self.clear_button.setFixedWidth(90)
        self.clear_button.setEnabled(False)
        self.clear_button.clicked.connect(self.clearDrawing)
        control_row.addWidget(self.clear_button)

        self.generate_button = QPushButton("Generate")
        self.generate_button.setObjectName("primaryButton")
        self.generate_button.setFixedWidth(112)
        self.generate_button.setEnabled(False)
        self.generate_button.clicked.connect(self.generateCharacter)
        control_row.addWidget(self.generate_button)
        layout.addLayout(control_row)

        text_label = QLabel("Text")
        text_label.setObjectName("fieldLabel")
        layout.addWidget(text_label)

        text_row = QHBoxLayout()
        text_row.setSpacing(12)

        self.output_text = QPlainTextEdit()
        self.output_text.setObjectName("outputText")
        self.output_text.setPlaceholderText("Type here, or generate a symbol to insert at the cursor.")
        self.output_text.setFixedHeight(96)
        self.output_text.textChanged.connect(self.onTextChanged)
        text_row.addWidget(self.output_text, stretch=1)

        self.copy_button = QPushButton("Copy to Clipboard")
        self.copy_button.setObjectName("outlineButton")
        self.copy_button.setFixedWidth(158)
        self.copy_button.setFixedHeight(38)
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(self.copyText)
        text_row.addWidget(self.copy_button)
        text_row.setAlignment(self.copy_button, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(text_row)

        self.canvas.drawingChanged.connect(self.onDrawingChanged)

        self.setStyleSheet("""
            QWidget#root {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #ecdcae, stop:0.55 #e3cd92, stop:1 #d6bb76);
                color: #4a3a0c;
                font-size: 13px;
            }
            QLabel { color: #4a3a0c; background: transparent; }
            QLabel#title {
                color: #9a7410;
                font-size: 24px;
                font-weight: 700;
            }
            QLabel#muted {
                color: #6f5d32;
                font-size: 12px;
            }
            QLabel#status {
                color: #7a5c0a;
                font-size: 12px;
                font-style: italic;
            }
            QLabel#fieldLabel {
                color: #6b500a;
                font-weight: 700;
            }
            QFrame#canvasFrame {
                background: #f2e5c2;
                border: 2px solid #d4af37;
                border-radius: 10px;
            }
            QPushButton {
                min-height: 36px;
                padding: 0 10px;
                border: 1px solid #c4a85c;
                border-radius: 8px;
                background: #f1e2b6;
                color: #4f3e0c;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #ead38e;
                border-color: #b8901f;
            }
            QPushButton#modeButton:checked,
            QPushButton#primaryButton:enabled {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #fbe38a, stop:0.5 #e6b93a, stop:1 #c9971c);
                border: 1px solid #a87b0f;
                color: #3b2a00;
            }
            QPushButton#modeButton:checked:hover,
            QPushButton#primaryButton:enabled:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #fff0a8, stop:0.5 #f0c64a, stop:1 #d4a325);
            }
            QPushButton:pressed {
                background: #e0b23a;
            }
            QPushButton:disabled {
                color: #a2926a;
                background: #e6d9b6;
                border-color: #d3c296;
            }
            QPlainTextEdit#outputText {
                color: #3b2a00;
                background: #f4e9cb;
                border: 1px solid #c4a85c;
                border-radius: 8px;
                padding: 9px 10px;
                font-size: 14px;
                selection-background-color: #d4af37;
                selection-color: #2b1f00;
            }
            QPlainTextEdit#outputText:focus {
                border: 2px solid #d4af37;
            }
        """)

    def _updateDrawingControls(self):
        has_drawing = self.canvas.hasDrawing()
        busy = self.classify_worker is not None
        self.clear_button.setEnabled(has_drawing and not self.capture_active)
        self.generate_button.setEnabled(has_drawing and not self.capture_active and not busy)
        self.math_button.setEnabled(not self.capture_active)
        self.greek_button.setEnabled(not self.capture_active)

    def setMode(self, category):
        """Keep one character group selected at all times."""
        if category not in ("math", "greek"):
            raise ValueError("Category must be 'math' or 'greek'.")
        self.category = category
        self.math_button.setChecked(category == "math")
        self.greek_button.setChecked(category == "greek")
        self.status_label.setText(f"{category.capitalize()} mode selected")

    def onDrawingChanged(self, has_drawing : bool):
        self._updateDrawingControls()
        if has_drawing and self.capture_active:
            self.status_label.setText("Sketching... release Ctrl+Shift+B when finished")

    def clearDrawing(self):
        """Erase the drawing without altering the text workspace."""
        self.canvas.clearCanvas()
        self.status_label.setText("Sketch cleared")

    def generateCharacter(self):
        """Convert the sketch, classify it with the selected model, and type it."""
        if self.capture_active:
            self.status_label.setText("Release Ctrl+Shift+B before generating")
            return
        if not self.canvas.hasDrawing():
            self.status_label.setText("Draw a symbol before generating")
            return
        if self.classify_worker is not None:
            self.status_label.setText("Still working on the previous symbol...")
            return

        self.canvas.endStroke()
        tensor = self.canvas.QImageToTensor(self.canvas.getImage())
        if self.save_input_path:
            self.canvas.saveTensorAsPng(tensor, self.save_input_path)
        self.imageReady.emit(tensor, self.category)

        worker = ClassifyWorker(tensor, self.category, self)
        worker.predicted.connect(self.onPredicted)
        worker.typed.connect(self.onTyped)
        worker.failed.connect(self.onClassifyFailed)
        worker.finished.connect(self.onClassifyFinished)
        self.classify_worker = worker
        self._updateDrawingControls()
        self.status_label.setText(f"Classifying with the {self.category} model...")
        self.output_text.setReadOnly(True)
        worker.start()

    def onPredicted(self, latex : str):
        characterMap = CharMap(self.classify_worker.category)
        character = characterMap.getUnicode(latex)

        cursor = self.output_text.textCursor()
        cursor.insertText(character)
        self.output_text.setTextCursor(cursor)

        self.canvas.clearCanvas()
        self.status_label.setText(
            f"Predicted {character}. Typing in ~3 s into the focused window..."
        )

    def onTyped(self, latex : str):
        characterMap = CharMap(self.classify_worker.category)
        character = characterMap.getUnicode(latex)
        self.status_label.setText(f"Typed {character}")

    def onClassifyFailed(self, message):
        self.status_label.setText(f"Classification error: {message}")

    def onClassifyFinished(self):
        self.classify_worker = None
        self.output_text.setReadOnly(False)
        self._updateDrawingControls()

    def insertPredictedSymbol(self, character : str):
        """Insert a Unicode character at the text cursor."""
        if not isinstance(character, str) or not character:
            raise ValueError("Expected a nonempty Unicode string.")
        self.output_text.insertPlainText(character)
        self.output_text.setFocus()
        self.canvas.clearCanvas()
        self.status_label.setText("Character inserted")

    def onTextChanged(self):
        self.copy_button.setEnabled(bool(self.output_text.toPlainText()))

    def copyText(self):
        text = self.output_text.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.status_label.setText("Text copied to clipboard")

    def startTouchpad(self):
        """Start the existing Linux reader only while the sketch key is held."""
        if self.touchpad_worker is not None:
            if self.touchpad_worker.isRunning():
                return
            self.touchpad_worker = None

        worker = TouchpadWorker(self)
        worker.boundsReady.connect(self.setTouchpadBounds)
        worker.rawPoint.connect(self.addRawTouchPoint)
        worker.strokeEnded.connect(self.endTouchStroke)
        worker.inputError.connect(self.onTouchpadError)
        worker.finished.connect(self.onTouchpadFinished)
        self.touchpad_worker = worker
        worker.start()

    def setTouchpadBounds(self, bounds : tuple):
        if not self.capture_active or self.sender() is not self.touchpad_worker:
            return
        self.touchpad_bounds = bounds
        self.status_label.setText("Sketching... release Ctrl+Shift+B when finished")

    def addRawTouchPoint(self, raw_x : float, raw_y : float):
        if self.touchpad_bounds is None or self.sender() is not self.touchpad_worker:
            return
        (min_x, max_x), (min_y, max_y) = self.touchpad_bounds
        if max_x == min_x or max_y == min_y:
            self.status_label.setText("Invalid touchpad coordinate bounds")
            return

        x = max(0.0, min(1.0, (raw_x - min_x) / (max_x - min_x)))
        y = max(0.0, min(1.0, (raw_y - min_y) / (max_y - min_y)))
        self.addTouchPoint(x, y)

    def addTouchPoint(self, x : float, y : float):
        if self.capture_active:
            self.canvas.addNormalizedPoint(x, y)

    def endTouchStroke(self):
        if self.capture_active:
            self.canvas.endStroke()

    def beginSketch(self):
        """Grab the touchpad and start drawing while Ctrl+Shift+B is held."""
        if not self.isVisible() or self.capture_active:
            return

        self.capture_active = True
        self.touchpad_bounds = None
        self.canvas.endStroke()  # New hold never connects to the previous stroke.
        self._updateDrawingControls()
        self.status_label.setText("Connecting to touchpad...")
        self.startTouchpad()

    def endSketch(self):
        """Release the touchpad and preserve the completed sketch."""
        if not self.capture_active:
            return

        self.capture_active = False
        self.stopTouchpad()
        self.canvas.endStroke()
        self._updateDrawingControls()
        self.status_label.setText(
            "Sketch ready. Click Generate or hold Ctrl+Shift+B to add more."
            if self.canvas.hasDrawing() else "Ready to sketch"
        )

    def toggleWindow(self):
        """Toggle the GUI visibility when Ctrl+M is pressed."""
        if self.isVisible():
            self.hideWindow()
        else:
            self.show()
            self.raise_()
            self.activateWindow()

    def hideWindow(self):
        """Return the touchpad to normal use before hiding the window."""
        self.endSketch()
        self.stopTouchpad()
        self.hide()

    def finishCapture(self):
        """Return the completed sketch; Generate handles classification later."""
        if self.capture_active:
            self.endSketch()
        return self.canvas.getImage() if self.canvas.hasDrawing() else None

    def stopTouchpad(self):
        worker = self.touchpad_worker
        if worker is not None:
            if worker.isRunning():
                worker.requestInterruption()
                worker.wait()  # The reader polls for interruption every 0.1 seconds.
            self.touchpad_worker = None

    def onTouchpadError(self, message : str):
        if self.sender() is not self.touchpad_worker:
            return
        if self.capture_active:
            self.capture_active = False
            self.canvas.endStroke()
            self._updateDrawingControls()
            self.status_label.setText(f"Touchpad error: {message}")

    def onTouchpadFinished(self):
        if self.sender() is not self.touchpad_worker:
            return
        self.touchpad_worker = None
        if self.capture_active:
            self.capture_active = False
            self.canvas.endStroke()
            self._updateDrawingControls()
            self.status_label.setText("Touchpad capture stopped")
    
    def startKeyboard(self):
        if self.keyboard_worker is not None:
            return

        worker = KeyboardWorker(self)

        worker.toggleRequested.connect(self.toggleWindow)
        worker.sketchStarted.connect(self.beginSketch)
        worker.sketchEnded.connect(self.endSketch)
        worker.inputError.connect(
            lambda message: self.status_label.setText(
                f"Keyboard error: {message}"
            )
        )

        self.keyboard_worker = worker
        worker.start()
    
    def stopKeyboard(self):
        if self.keyboard_worker is not None:
            self.keyboard_worker.requestInterruption()
            self.keyboard_worker.wait()
            self.keyboard_worker = None

    def closeEvent(self, event):
        self.endSketch()
        self.stopTouchpad()
        self.stopKeyboard()
        if self.classify_worker is not None:
            self.classify_worker.wait()
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="Handwriting Input")
    parser.add_argument("--mode", choices=("math", "greek"), default="math")
    parser.add_argument("--save-input", metavar="PNG",
                        help="save each 32x32 model input to this file for checking")
    args = parser.parse_args()

    app = QApplication(sys.argv)

    window = HandwritingWindow(save_input_path=args.save_input)
    window.setMode(args.mode)
    window.startKeyboard()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
