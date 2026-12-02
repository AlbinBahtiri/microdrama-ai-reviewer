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
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(path),
                    "-vf", f"fps={fps},scale=-2:{height}", "-q:v", "4",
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


def _hs_hist(img):
    s = cv2.resize(img, (160, 90))
    h = cv2.calcHist([cv2.cvtColor(s, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h)
    return h, s


def _struct(img):
    """Tiny grayscale thumbnail normalised for brightness/contrast: compares layout, not colour.
    Catches cuts between dark shots with the same palette that a colour histogram misses."""
    x = cv2.cvtColor(cv2.resize(img, (36, 64)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-3)


def detect_shots_fr(fr, corr_thresh=0.6, diff_thresh=38.0, min_len=0.5, struct_thresh=0.85,
                    grad_thresh=0.45, grad_gap=1.0):
    """Hard cuts: colour-histogram drop, big pixel difference, or a structural-difference spike
    (a single-frame jump much larger than its neighbours, so camera motion is not taken for a cut).
    Then gradual transitions (dissolves, morphs): inside long shots, split where frames grad_gap s apart differ."""
    hists, small, structs = [], [], []
    for p in fr.files:
        img = cv2.imread(p)
        h, s = _hs_hist(img)
        hists.append(h), small.append(s), structs.append(_struct(img))
    n = len(fr.files)
    sd = np.zeros(n)
    for i in range(1, n):
        sd[i] = float(np.mean(np.abs(structs[i] - structs[i - 1])))
    cuts = [0.0]
    for i in range(1, n):
        t = i / fr.fps
        corr = cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_CORREL)
        pix = float(np.mean(cv2.absdiff(small[i - 1], small[i])))
        neigh = np.concatenate([sd[max(1, i - 3):i], sd[i + 1:i + 4]])
        spike = sd[i] > struct_thresh and (neigh.size == 0 or sd[i] > 2.5 * float(np.median(neigh)))
        if (corr < corr_thresh or pix > diff_thresh or spike) and t - cuts[-1] >= min_len:
            cuts.append(t)
    gap = max(1, int(grad_gap * fr.fps))
    extra = []
    for a, b in zip(cuts, cuts[1:] + [fr.duration]):
        i0, i1 = int(a * fr.fps), min(int(b * fr.fps), len(hists)) - 1
        if b - a < 3.0:
            continue
        last = a
        for i in range(i0, i1 - gap + 1):
            t = (i + gap / 2) / fr.fps
            if cv2.compareHist(hists[i], hists[i + gap], cv2.HISTCMP_CORREL) < grad_thresh \
                    and t - last >= 1.5 and b - t >= 1.5:
                extra.append(round(t * fr.fps) / fr.fps)
                last = t
    cuts = sorted(cuts + extra)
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

def _label(img, text, y):
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def shot_grid(fr, shots, first_index, tile_h=400):
    """One image: a column per shot with its first, middle and last frame, each labelled S<n> + timecode."""
    cols = []
    for j, (a, b) in enumerate(shots):
        n = first_index + j + 1
        ta, tb = a + 0.1, max(a + 0.1, b - 0.15)
        pair = []
        for t, tag in ((ta, "start"), ((ta + tb) / 2, "mid"), (tb, "end")):
            f = fr.get(t)
            f = cv2.resize(f, (int(f.shape[1] * tile_h / f.shape[0]), tile_h))
            _label(f, f"S{n} {tag} {t:.1f}s", 26)
            pair.append(cv2.copyMakeBorder(f, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        cols.append(np.vstack(pair))
    h = max(c.shape[0] for c in cols)
    cols = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 0, cv2.BORDER_CONSTANT) for c in cols]
    return _jpeg(np.hstack(cols), 2000)


def shot_sheets(fr, shots, per_sheet=30, cols=6, tile_h=300):
    """Contact sheets with one tile per shot (its middle frame), labelled S<n> and start time."""
    sheets = []
    for i0 in range(0, len(shots), per_sheet):
        tiles = []
        for k in range(i0, min(len(shots), i0 + per_sheet)):
            a, b = shots[k]
            f = fr.get((a + b) / 2)
            f = cv2.resize(f, (int(f.shape[1] * tile_h / f.shape[0]), tile_h))
            _label(f, f"S{k + 1} {a:.1f}s", 24)
            tiles.append(cv2.copyMakeBorder(f, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        sheets.append(_jpeg(sheet, 1568))
    return sheets
