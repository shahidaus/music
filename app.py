import sys, os, logging
from PySide6.QtCore import QThread, Signal, QUrl, QSettings
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import *
import engine

logging.basicConfig(filename=os.path.join(os.path.expanduser("~"), "ai_singing_studio.log"), level=logging.INFO)

class FileRow(QWidget):
    def __init__(self, filt):
        super().__init__()
        self.edit = QLineEdit(placeholderText="Drop a file here or click Browse", readOnly=True)
        b = QPushButton("Browse")
        b.clicked.connect(lambda: self.set(QFileDialog.getOpenFileName(self, filter=filt)[0]))
        row = QHBoxLayout(self)
        row.addWidget(self.edit)
        row.addWidget(b)
        self.edit.setAcceptDrops(False)
        self.setAcceptDrops(True)

    def set(self, p):
        if p:
            self.edit.setText(p)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.set(e.mimeData().urls()[0].toLocalFile())

class Job(QThread):
    progress, done, failed = Signal(int), Signal(str), Signal(str)
    def __init__(self, kw):
        super().__init__()
        self.kw = kw
    def run(self):
        try:
            engine.generate(progress=self.progress.emit, **self.kw)
            self.done.emit(self.kw["out"])
        except Exception as e:
            logging.exception("generation failed")
            self.failed.emit(str(e))

class Main(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Singing Studio")
        self.resize(640, 360)
        self.cfg = QSettings("AISingingStudio", "App")
        f = QFormLayout(self)
        self.src = FileRow("Photo or video (*.jpg *.jpeg *.png *.webp *.mp4 *.mov *.avi *.mkv *.webm)")
        self.aud = FileRow("Audio (*.mp3 *.wav *.m4a *.aac *.flac)")
        self.model = FileRow("Wav2Lip model (*.onnx)")
        self.model.set(self.cfg.value("model", ""))
        self.res = QComboBox()
        self.res.addItems(["480", "720", "1080"])
        self.res.setCurrentText("720")
        self.fps = QComboBox()
        self.fps.addItems(["24", "30", "60"])
        self.face = QSpinBox(minimum=1, maximum=20)
        self.mark = QCheckBox("Add “AI generated” watermark", checked=True)
        self.ok = QCheckBox("I own this media or have permission to use the likeness and audio")
        self.go = QPushButton("Generate")
        self.bar = QProgressBar()
        for label, w in [("Photo / video", self.src), ("Audio", self.aud), ("Model", self.model),
                         ("Max height", self.res), ("Photo FPS", self.fps), ("Face (from left)", self.face)]:
            f.addRow(label, w)
        for w in (self.mark, self.ok, self.go, self.bar):
            f.addRow(w)
        self.go.clicked.connect(self.start)

    def start(self):
        s, a, m = (r.edit.text() for r in (self.src, self.aud, self.model))
        if not all(os.path.isfile(p) for p in (s, a, m)):
            return QMessageBox.warning(self, "Missing file", "Choose a photo or video, audio and model.")
        if not self.ok.isChecked():
            return QMessageBox.warning(self, "Consent", "Please confirm you have permission.")
        out = QFileDialog.getSaveFileName(self, "Save video", "result.mp4", "MP4 (*.mp4)")[0]
        if not out:
            return
        if os.path.abspath(out) in (os.path.abspath(s), os.path.abspath(a)):
            return QMessageBox.warning(self, "Output", "Choose a new file name.")
        self.cfg.setValue("model", m)
        self.job = Job(dict(source=s, audio=a, model=m, out=out, height=int(self.res.currentText()),
                            fps=int(self.fps.currentText()), face_index=self.face.value() - 1,
                            watermark=self.mark.isChecked()))
        self.job.progress.connect(self.bar.setValue)
        self.job.done.connect(lambda p: QDesktopServices.openUrl(QUrl.fromLocalFile(p)))
        self.job.failed.connect(lambda e: QMessageBox.critical(self, "Error", e))
        self.job.finished.connect(lambda: self.go.setEnabled(True))
        self.go.setEnabled(False)
        self.job.start()

    def closeEvent(self, e):
        if not self.go.isEnabled():
            e.ignore()

app = QApplication(sys.argv)
win = Main()
win.show()
sys.exit(app.exec())
