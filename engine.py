"""Lip-sync pipeline: Wav2Lip (ONNX) applied only to the lower face."""
import subprocess, tempfile, os
import cv2, numpy as np, librosa, imageio_ffmpeg, onnxruntime as ort

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
IMAGES = (".jpg", ".jpeg", ".png", ".webp")

def load_audio(path):
    r = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                        "-ar", "16000", "-"], capture_output=True, creationflags=NOWIN)
    if r.returncode or not r.stdout:
        raise ValueError("Could not read the audio file.")
    return np.frombuffer(r.stdout, np.float32)

def melspec(wav):
    y = np.append(wav[0], wav[1:] - 0.97 * wav[:-1])
    s = np.abs(librosa.stft(y, n_fft=800, hop_length=200, win_length=800))
    basis = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    db = 20 * np.log10(np.maximum(1e-5, basis @ s)) - 20
    return np.clip(8 * (db + 100) / 100 - 4, -4, 4).astype(np.float32)

class Faces:
    def __init__(self, index):
        self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.index, self.box = index, None

    def find(self, img):
        found = self.det.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 6, minSize=(64, 64))
        if len(found) == 0:
            return None
        if self.box is None:  # face 0 = leftmost
            found = sorted(found, key=lambda f: f[0])
            if self.index >= len(found):
                raise ValueError(f"Only {len(found)} face(s) detected.")
            x, y, w, h = found[self.index]
            new = np.array([x, y, x + w, y + h * 1.1], float)
        else:  # track the nearest face, then smooth
            c = (self.box[:2] + self.box[2:]) / 2
            x, y, w, h = min(found, key=lambda f: np.hypot(f[0] + f[2] / 2 - c[0], f[1] + f[3] / 2 - c[1]))
            if np.hypot(x + w / 2 - c[0], y + h / 2 - c[1]) > w:
                return None
            new = 0.6 * self.box + 0.4 * np.array([x, y, x + w, y + h * 1.1])
        self.box = new
        b = new.astype(int)
        return max(b[0], 0), max(b[1], 0), min(b[2], img.shape[1]), min(b[3], img.shape[0])

def frames(path):
    """Yield frames forever; a short video is looped."""
    if path.lower().endswith(IMAGES):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image.")
        while True:
            yield img.copy()
    while True:
        cap, got = cv2.VideoCapture(path), False
        while True:
            ok, f = cap.read()
            if not ok:
                break
            got = True
            yield f
        cap.release()
        if not got:
            raise ValueError("Unsupported or empty video.")

def generate(source, audio, model, out, height=720, fps=25, face_index=0,
             watermark=True, progress=lambda p: None):
    if not source.lower().endswith(IMAGES):
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS) or fps
        cap.release()
    wav = load_audio(audio)
    mel = melspec(wav)
    total = int(np.ceil(len(wav) / 16000 * fps))
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False  # required by DirectML
    wanted = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    net = ort.InferenceSession(model, opts, providers=wanted)
    faces, src, proc, hits = Faces(face_index), frames(source), None, 0
    log = open(os.path.join(tempfile.gettempdir(), "ai_singing_ffmpeg.log"), "w")
    try:
        for i in range(total):
            img = next(src)
            h0, w0 = img.shape[:2]
            h = min(height, h0) // 2 * 2
            w = int(w0 * h / h0) // 2 * 2
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            box = faces.find(img)
            if box:
                hits += 1
                x1, y1, x2, y2 = box
                crop = img[y1:y2, x1:x2]
                small = cv2.resize(crop, (96, 96))
                masked = small.copy()
                masked[48:] = 0
                face = np.concatenate([masked, small], 2).transpose(2, 0, 1)[None].astype(np.float32) / 255
                start = min(int(i * 80 / fps), max(mel.shape[1] - 16, 0))
                chunk = mel[:, start:start + 16]
                chunk = np.pad(chunk, ((0, 0), (0, 16 - chunk.shape[1])), mode="edge")
                pred = net.run(None, {"mel": chunk[None, None], "face": face})[0][0]
                pred = cv2.resize(np.clip(pred.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8),
                                  (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
                ch, cw = crop.shape[:2]
                mask = np.zeros((ch, cw), np.float32)
                mask[int(ch * .55):int(ch * .95), int(cw * .12):int(cw * .88)] = 1
                mask = cv2.GaussianBlur(mask, (0, 0), max(cw * .04, 1))[..., None]
                img[y1:y2, x1:x2] = (pred * mask + crop * (1 - mask)).astype(np.uint8)
            elif source.lower().endswith(IMAGES):
                raise ValueError("No face detected. Use a clear, front-facing photo.")
            if watermark:
                cv2.putText(img, "AI generated", (10, h - 12), 0, .6, (255, 255, 255), 1, cv2.LINE_AA)
            if proc is None:
                proc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-i", audio, "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", out],
                    stdin=subprocess.PIPE, stderr=log, creationflags=NOWIN)
            proc.stdin.write(img.tobytes())
            progress(int((i + 1) * 100 / total))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Video export failed. See {log.name}")
        if not hits:
            raise ValueError("No face detected in the video.")
    finally:
        if proc and proc.poll() is None:
            proc.kill()
        log.close()
