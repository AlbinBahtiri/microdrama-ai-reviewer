"""Low-level video helpers: probing, shot detection, frame extraction."""
import cv2, numpy as np
import glob,os,subprocess,imageio_ffmpeg

def probe(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = dict(fps=fps, frames=n, duration=n / fps,
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def _hist(frame):
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h)
    return h, small


def detect_shots(path, corr_thresh=0.6, diff_thresh=38.0, min_len=0.5):
    """Hard-cut detection: histogram correlation drop OR large mean pixel difference.
    Returns list of (start, end) in seconds."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cuts, prev_h, prev_s, i = [0.0], None, None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps
        h, s = _hist(f)
        if prev_h is not None:
            corr = cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL)
            diff = float(np.mean(cv2.absdiff(prev_s, s)))
            if (corr < corr_thresh or diff > diff_thresh) and t - cuts[-1] >= min_len:
                cuts.append(t)
        prev_h, prev_s, i = h, s, i + 1
    cap.release()
    dur = i / fps
    ends = cuts[1:] + [dur]
    return [(a, b) for a, b in zip(cuts, ends) if b - a > 0.05]


def frame_at(path, t, max_side=768):
    """JPEG bytes of the frame at time t (seconds)."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        return None, None
    return _jpeg(f, max_side), f


def _jpeg(f, max_side=768):
    h, w = f.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def contact_sheet(path, times, cols=6, tile_h=240):
    """One image of many frames, each stamped with its timecode (for the story pass)."""
    tiles = []
    for t in times:
        _, f = frame_at(path, t)
        if f is None:
            continue
        f = cv2.resize(f, (int(f.shape[1] * tile_h / f.shape[0]), tile_h))
        cv2.putText(f, f"{t:.1f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(f)
    if not tiles:
        return None
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return _jpeg(np.vstack(rows), 1800)


def sharpness(frame):
    return float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def extract_frames(path, outdir, fps=4, height=480):
    os.makedirs(outdir, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-threads", "1", "-i", str(path),
                    "-vf", f"fps={fps},scale=-2:{height}", "-q:v", "4", "-threads", "1",
                    f"{outdir}/f%05d.jpg"], check=True, capture_output=True)
    return sorted(glob.glob(f"{outdir}/f*.jpg")), fps


class Frames:
    def __init__(self, files, fps):
        self.files, self.fps = files, fps

    @property
    def duration(self):
        return len(self.files) / self.fps

    def _i(self, t):
        return min(max(int(t * self.fps), 0), len(self.files) - 1)

    def get(self, t):
        return cv2.imread(self.files[self._i(t)])

    def jpeg(self, t):
        with open(self.files[self._i(t)], "rb") as f:
            return f.read()


def detect_shots_fr(fr, corr_thresh=0.6, diff_thresh=38.0, min_len=0.5):
    cuts, prev_h, prev_s = [0.0], None, None
    for i, p in enumerate(fr.files):
        s = cv2.resize(cv2.imread(p), (160, 90))
        h = cv2.calcHist([cv2.cvtColor(s, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(h, h)
        t = i / fr.fps
        if prev_h is not None:
            corr = cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL)
            if (corr < corr_thresh or float(np.mean(cv2.absdiff(prev_s, s))) > diff_thresh) and t - cuts[-1] >= min_len:
                cuts.append(t)
        prev_h, prev_s = h, s
    ends = cuts[1:] + [fr.duration]
    return [(a, b) for a, b in zip(cuts, ends) if b - a > 0.05]


def contact_sheet_fr(fr, times, cols=6, tile_h=200):
    tiles = []
    for t in times:
        f = fr.get(t)
        f = cv2.resize(f, (int(f.shape[1] * tile_h / f.shape[0]), tile_h))
        cv2.putText(f, f"{t:.1f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(f)
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    return cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()