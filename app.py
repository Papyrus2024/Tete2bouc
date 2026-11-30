# Santa Live v6.2 - face swap + voix en direct (WebRTC), enregistrement, live RTMP
import os, time, queue, asyncio, subprocess, threading, atexit, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import cv2
import gradio as gr
import onnxruntime as ort
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
import aiortc.codecs.vpx as _vpx
import aiortc.codecs.h264 as _h264
import insightface
from insightface.app import FaceAnalysis
from fastrtc import Stream, AsyncAudioVideoStreamHandler
from fastrtc import get_cloudflare_turn_credentials, get_cloudflare_turn_credentials_async

# ---------- Configuration ----------
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("MODELS_DIR", os.path.join(HERE, "models"))
REC_DIR = os.environ.get("REC_DIR", "/workspace/recordings")
PORT = int(os.environ.get("PORT", "7860"))
KID = os.environ["TURN_KEY_ID"]
KTOK = os.environ["TURN_KEY_API_TOKEN"]
SR = 48000
KEEP_FRAMES = 3
LIVE_W, LIVE_H = 720, 1280
QUALITY = {1: 480, 2: 640, 3: 960, 4: 1280}  # largeur de traitement
VOICES = {"Micro normal": 1.0, "Pere Noel (grave)": 0.8, "Tres grave": 0.68}

# Debit WebRTC : aiortc plafonne a 1.5 Mbit/s par defaut (flou)
BITRATE_MAX = int(os.environ.get("BITRATE_MAX", "8000000"))
for _c in (_vpx, _h264):
    _c.DEFAULT_BITRATE = 3_000_000
    _c.MIN_BITRATE = 1_000_000
    _c.MAX_BITRATE = BITRATE_MAX

os.makedirs(REC_DIR, exist_ok=True)
P = ["CUDAExecutionProvider", "CPUExecutionProvider"]
ROOT = os.path.join(MODELS, "insightface")
detector = FaceAnalysis(name="buffalo_l", root=ROOT, allowed_modules=["detection"], providers=P)
detector.prepare(ctx_id=0, det_size=(320, 320), det_thresh=0.3)
encoder = FaceAnalysis(name="buffalo_l", root=ROOT, allowed_modules=["detection", "recognition"], providers=P)
encoder.prepare(ctx_id=0, det_size=(320, 320))
swapper = insightface.model_zoo.get_model(os.path.join(MODELS, "inswapper_128_fp16.onnx"), providers=P)

# ---------- Amelioration du visage (GFPGAN, optionnelle) ----------
FFHQ = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                 [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float32)


class Enhancer:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=P)
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        self.size = inp.shape[2] if isinstance(inp.shape[2], int) else 512
        s = self.size
        m = np.zeros((s, s), np.float32)
        cv2.ellipse(m, (s // 2, int(s * 0.52)), (int(s * 0.36), int(s * 0.44)), 0, 0, 360, 1.0, -1)
        self.mask = cv2.GaussianBlur(m, (0, 0), s * 0.04) * 0.85

    def __call__(self, bgr, kps):
        s = self.size
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), FFHQ * s, method=cv2.LMEDS)
        if M is None:
            return bgr
        crop = cv2.warpAffine(bgr, M, (s, s), borderMode=cv2.BORDER_REFLECT)
        x = (crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        y = self.sess.run(None, {self.name: x})[0][0]
        y = ((np.clip(y.transpose(1, 2, 0), -1, 1) + 1) * 127.5).astype(np.uint8)[:, :, ::-1]
        if y.shape[0] != s:
            y = cv2.resize(y, (s, s))
        h, w = bgr.shape[:2]
        Mi = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(y, Mi, (w, h), borderMode=cv2.BORDER_REPLICATE)
        m = cv2.warpAffine(self.mask, Mi, (w, h))[:, :, None]
        return (back * m + bgr * (1 - m)).astype(np.uint8)


enhancer = None
_gp = os.path.join(MODELS, "gfpgan.onnx")
if os.path.exists(_gp):
    try:
        enhancer = Enhancer(_gp)
        print("GFPGAN charge, entree", enhancer.size, flush=True)
    except Exception as e:
        print("GFPGAN indisponible :", e, flush=True)

# ---------- Traitement image ----------
S = {"key": None, "src": None, "last": None, "miss": 0, "enh_err": False}
SINK = {"rec": None, "live": None}


def big(faces):
    return max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))


def load_source(img):
    if not isinstance(img, np.ndarray):
        return
    key = (img.shape, int(img[::8, ::8].sum()))
    if key == S["key"]:
        return
    S["key"] = key
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    faces = encoder.get(bgr)
    if not faces:
        pad = cv2.copyMakeBorder(bgr, 150, 150, 150, 150, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = encoder.get(pad)
    S["src"] = big(faces) if faces else None
    print("Visage source :", "OK" if faces else "NON DETECTE", flush=True)


def process(bgr, width, enhance):
    h, w = bgr.shape[:2]
    if w > width:
        bgr = cv2.resize(bgr, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    if S["src"] is None:
        return bgr
    faces = detector.get(bgr)
    tgt = None
    if faces:
        tgt = big(faces)
        S["last"], S["miss"] = tgt, 0
    elif S["last"] is not None and S["miss"] < KEEP_FRAMES:
        tgt = S["last"]
        S["miss"] += 1
    if tgt is not None:
        bgr = swapper.get(bgr, tgt, S["src"], paste_back=True)
        if enhance and enhancer is not None and not S["enh_err"]:
            try:
                bgr = enhancer(bgr, tgt.kps)
            except Exception as e:
                S["enh_err"] = True
                print("GFPGAN desactive (erreur) :", e, flush=True)
    return bgr


def fit(img, w, h):
    ih, iw = img.shape[:2]
    s = min(w/iw, h/ih)
    nw, nh = int(iw*s) // 2 * 2, int(ih*s) // 2 * 2
    r = cv2.resize(img, (nw, nh))
    t, l = (h-nh)//2, (w-nw)//2
    return cv2.copyMakeBorder(r, t, h-nh-t, l, w-nw-l, cv2.BORDER_CONSTANT, value=(0, 0, 0))


# ---------- Voix ----------
class PitchShifter:
    """Pitch shift temps reel (ligne a retard, 2 tetes croisees)."""
    def __init__(self, win=1920, size=8192):
        self.buf = np.zeros(size, np.float32)
        self.size, self.win = size, win
        self.w = 0
        self.d = 0.0

    def process(self, x, ratio):
        n = len(x)
        idx = (self.w + np.arange(n)) % self.size
        self.buf[idx] = x
        d1 = (self.d + (1.0 - ratio) * np.arange(n)) % self.win
        self.d = float((self.d + (1.0 - ratio) * n) % self.win)
        d2 = (d1 + self.win / 2) % self.win
        out = np.zeros(n, np.float32)
        for d in (d1, d2):
            pos = (self.w + np.arange(n) - d) % self.size
            i0 = np.floor(pos).astype(int)
            f = pos - i0
            s = self.buf[i0] * (1 - f) + self.buf[(i0 + 1) % self.size] * f
            out += s * (1 - np.abs(2 * d / self.win - 1))
        self.w = (self.w + n) % self.size
        return out


# ---------- Sorties ffmpeg (enregistrement / live) ----------
class FFSink:
    """Envoie video (stdin) + audio (fifo) a ffmpeg via des threads."""
    def __init__(self, w, h, out_args, label):
        self.w, self.h, self.label = w, h, label
        self.fifo = f"/tmp/santa_audio_{label}_{int(time.time()*1000)}.pcm"
        os.mkfifo(self.fifo)
        cmd = ["ffmpeg", "-loglevel", "error", "-y",
               "-thread_queue_size", "512", "-use_wallclock_as_timestamps", "1",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-i", "-",
               "-thread_queue_size", "512", "-use_wallclock_as_timestamps", "1",
               "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", self.fifo,
               "-af", "aresample=async=1"] + out_args
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, preexec_fn=lambda: os.nice(10))
        self.vq, self.aq = queue.Queue(maxsize=60), queue.Queue(maxsize=500)
        self.last = time.time()
        threading.Thread(target=self._video, daemon=True).start()
        threading.Thread(target=self._audio, daemon=True).start()

    def _video(self):
        try:
            while (b := self.vq.get()) is not None:
                self.proc.stdin.write(b)
        except Exception as e:
            print(f"[{self.label}] video :", e, flush=True)
        try:
            self.proc.stdin.close()
        except Exception:
            pass

    def _audio(self):
        try:
            with open(self.fifo, "wb") as f:
                while (b := self.aq.get()) is not None:
                    f.write(b)
        except Exception as e:
            print(f"[{self.label}] audio :", e, flush=True)

    def alive(self):
        return self.proc.poll() is None

    def video(self, bgr):
        self.last = time.time()
        if bgr.shape[1] != self.w or bgr.shape[0] != self.h:
            bgr = cv2.resize(bgr, (self.w, self.h))
        try:
            self.vq.put_nowait(bgr.tobytes())
        except queue.Full:
            pass

    def audio(self, pcm):
        try:
            self.aq.put_nowait(pcm.astype(np.int16).tobytes())
        except queue.Full:
            pass

    def close(self, msg, block=False):
        self.vq.put(None)
        self.aq.put(None)
        if block:
            try:
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
            print(msg, flush=True)
            return
        def wait():
            self.proc.wait()
            try:
                os.remove(self.fifo)
            except OSError:
                pass
            print(msg, flush=True)
        threading.Thread(target=wait, daemon=True).start()


def update_sinks(bgr, rec_on, live_on, url):
    if rec_on and SINK["rec"] is None:
        h, w = bgr.shape[:2]
        path = os.path.join(REC_DIR, time.strftime("santa_%Y%m%d_%H%M%S.mp4"))
        SINK["rec"] = FFSink(w // 2 * 2, h // 2 * 2,
                             ["-r", "30", "-c:v", "libx264", "-preset", "superfast", "-crf", "20", "-threads", "2",
                              "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                              "-movflags", "+frag_keyframe+empty_moov+default_base_moof", path], "rec")
        SINK["rec"].path = path
        print("Enregistrement demarre :", path, flush=True)
    if not rec_on and SINK["rec"] is not None:
        p = SINK["rec"].path
        SINK["rec"].close(f"Video sauvegardee -> /gradio_api/file={p}")
        SINK["rec"] = None
    url = (url or "").strip()
    if live_on and url and SINK["live"] is None:
        SINK["live"] = FFSink(LIVE_W, LIVE_H,
                              ["-r", "30", "-c:v", "libx264", "-preset", "superfast", "-tune", "zerolatency", "-threads", "2",
                               "-pix_fmt", "yuv420p", "-g", "60", "-b:v", "4000k", "-maxrate", "4000k",
                               "-bufsize", "8000k", "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
                               "-f", "flv", url], "live")
        print("Live demarre", flush=True)
    if SINK["live"] is not None and (not live_on or not SINK["live"].alive()):
        msg = "Live arrete" if not live_on else "Live coupe : verifie l'URL / la cle"
        SINK["live"].close(msg)
        SINK["live"] = None
    if SINK["rec"] is not None:
        SINK["rec"].video(bgr)
    if SINK["live"] is not None:
        SINK["live"].video(fit(bgr, LIVE_W, LIVE_H))


def _watchdog():
    """Ferme enregistrement/live si plus aucune image n'arrive (onglet ferme, coupure)."""
    while True:
        time.sleep(2)
        for k in ("rec", "live"):
            sk = SINK[k]
            if sk is not None and time.time() - sk.last > 4:
                SINK[k] = None
                p = getattr(sk, "path", "")
                sk.close(f"Plus d'image : {k} ferme automatiquement {p}")


def _shutdown():
    for k in ("rec", "live"):
        sk = SINK[k]
        if sk is not None:
            SINK[k] = None
            sk.close(f"Arret : {k} finalise {getattr(sk, 'path', '')}", block=True)


threading.Thread(target=_watchdog, daemon=True).start()
atexit.register(_shutdown)


# ---------- Interface ----------
INPUTS = [
    gr.Image(label="Photo source", type="numpy"),
    gr.Radio(list(VOICES), value="Micro normal", label="Voix"),
    gr.Checkbox(label="Ecouter le retour audio (casque conseille)", value=False),
    gr.Slider(1, 4, value=2, step=1, label="Qualite video (1 = fluide ... 4 = HD)"),
    gr.Checkbox(label="Amelioration du visage (GFPGAN)", value=False, interactive=enhancer is not None),
    gr.Checkbox(label="Enregistrer la video", value=False),
    gr.Checkbox(label="Diffuser en live (RTMP)", value=False),
    gr.Textbox(label="URL RTMP + cle de stream", type="password", placeholder="rtmp://serveur/app/CLE"),
]
N = len(INPUTS)


class SantaHandler(AsyncAudioVideoStreamHandler):
    def __init__(self):
        super().__init__(expected_layout="mono", output_sample_rate=SR, input_sample_rate=SR)
        self.vout = asyncio.Queue(maxsize=2)
        self.aout = asyncio.Queue(maxsize=50)
        self.shifter = PitchShifter()
        self.last_fetch = 0.0
        self.latest = None
        self.new = asyncio.Event()
        self.worker = None

    def copy(self):
        return SantaHandler()

    async def start_up(self):
        pass

    def arg(self, i, default=None):
        """i = position (1..N) dans INPUTS ; lu depuis la fin de latest_args."""
        a = self.latest_args
        if not isinstance(a, list) or len(a) < N:
            return default
        v = a[len(a) - N - 1 + i]
        return default if v is None else v

    async def receive(self, frame):
        _, arr = frame
        x = arr.reshape(-1).astype(np.float32)
        voice = self.arg(2, "Micro normal")
        ratio = VOICES.get(voice, 1.0) if isinstance(voice, str) else 1.0
        if ratio != 1.0:
            x = self.shifter.process(x, ratio)
        pcm = np.clip(x, -32768, 32767).astype(np.int16)
        for k in ("rec", "live"):
            if SINK[k] is not None:
                SINK[k].audio(pcm)
        out = pcm if self.arg(3, False) else np.zeros_like(pcm)
        if self.aout.full():
            self.aout.get_nowait()
        self.aout.put_nowait((SR, out.reshape(1, -1)))

    async def emit(self):
        return await self.aout.get()

    async def video_receive(self, frame):
        """Ne fait que garder la derniere image : jamais de file d'attente qui s'accumule."""
        now = time.time()
        if now - self.last_fetch > 1.0:
            self.last_fetch = now
            try:
                await self.fetch_args()
            except Exception:
                pass
        self.latest = frame
        self.new.set()
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._work())

    async def _work(self):
        """Traite toujours l'image la plus recente ; les images en retard sont sautees."""
        while True:
            await self.new.wait()
            self.new.clear()
            frame, self.latest = self.latest, None
            if frame is None:
                continue
            try:
                await asyncio.to_thread(load_source, self.arg(1))
                try:
                    width = QUALITY.get(int(self.arg(4, 2)), 640)
                except (TypeError, ValueError):
                    width = 640
                bgr = await asyncio.to_thread(process, frame, width, bool(self.arg(5, False)))
                update_sinks(bgr, bool(self.arg(6, False)), bool(self.arg(7, False)), self.arg(8, ""))
                if self.vout.full():
                    self.vout.get_nowait()
                self.vout.put_nowait(bgr)
            except Exception as e:
                print("Erreur traitement image :", e, flush=True)

    def shutdown(self):
        if self.worker is not None:
            self.worker.cancel()

    async def video_emit(self):
        return await self.vout.get()


async def turn():
    return await get_cloudflare_turn_credentials_async(turn_key_id=KID, turn_key_api_token=KTOK)

stream = Stream(
    handler=SantaHandler(),
    modality="audio-video",
    mode="send-receive",
    concurrency_limit=3,
    additional_inputs=INPUTS,
    track_constraints={
        "video": {"facingMode": "user", "width": {"ideal": 1280}, "height": {"ideal": 720},
                  "frameRate": {"ideal": 30}},
        "audio": {"echoCancellation": True, "noiseSuppression": True, "autoGainControl": True,
                  "channelCount": 1},
    },
    ui_args={"title": "Santa Live"},
    rtc_configuration=turn,
    server_rtc_configuration=get_cloudflare_turn_credentials(turn_key_id=KID, turn_key_api_token=KTOK, ttl=86400),
)
stream.ui.css = (stream.ui.css or "") + "footer{display:none !important} .gradio-container{padding-bottom:90px !important}"
stream.ui.launch(server_name="0.0.0.0", server_port=PORT, show_api=False, allowed_paths=[REC_DIR])
