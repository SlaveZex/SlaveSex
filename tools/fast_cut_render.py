import subprocess, sys, math, numpy as np, cv2

SRC, OUT, ACC = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, SFPS, OFPS = 720, 1280, 60, 30
BEATS = [0.07,0.46,0.93,1.39,1.86,2.3,2.76,3.23,3.69,4.16,4.6,5.06,5.53,5.99,6.46,6.9,7.36,
         7.83,8.29,8.75,9.22,9.68,10.15,10.59,11.05,11.52,11.98,12.45,12.91,13.37,13.84,14.3,14.76]
CUTS = [3.967, 7.633, 11.167]
CUT_FX = ['zoom', 'whip', 'spin']
DUR, TAIL = 15.1667, 1.6
TOTAL = DUR + TAIL
# accent freezes: (start, end, source-frame time, mask file)
ACCENTS = [(0.93, 1.86, 0.93, 'mu_0.93'), (5.53, 6.46, 5.53, 'm_5.53'), (12.91, 13.84, 12.91, 'm_12.91')]
OUTRO_MASK = 'm_15.1'

raw = subprocess.run(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'],
                     stdout=subprocess.PIPE).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); N = len(F)

def load_mask(name):
    m = cv2.imread(f'{ACC}/{name}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    m = cv2.resize(m, (W, H))
    m = np.clip((m - 0.35) / 0.3, 0, 1)
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8))
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 4000: keep[lab == i] = 1
    m = m * cv2.dilate(keep, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 1.2)
MASKS = {a[3]: load_mask(a[3]) for a in ACCENTS}; MASKS[OUTRO_MASK] = load_mask(OUTRO_MASK)

# ---- velocity remap (anchored every 2 beats + cuts)
bounds = [0.0] + BEATS[::2]
bounds = [b for b in bounds if all(abs(b-c) > 0.15 for c in CUTS)] + CUTS + [DUR]
bounds = sorted(set(round(b, 3) for b in bounds))
def remap(t):
    if t >= DUR: return DUR - 1/SFPS
    for a, b in zip(bounds, bounds[1:]):
        if a <= t < b:
            L = b - a; A = 0.72 if L > 0.45 else (0.45 if L > 0.25 else 0.0)
            u = (t - a) / L
            return a + L * (u - A*math.sin(2*math.pi*u)/(2*math.pi))
    return t
def sf(s): return F[min(max(int(round(s*SFPS)), 0), N-1)]
def since(t, arr):
    p = [x for x in arr if x <= t + 1e-6]; return t - p[-1] if p else 99.0
def env(dt, k): return math.exp(-dt*k) if dt < 50 else 0.0
def beat_index(t):
    return max([i for i, b in enumerate(BEATS) if b <= t + 1e-6], default=-1)
def scene(t): return sum(1 for c in CUTS if c <= t)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r = np.sqrt(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)
VIG = np.clip(1.15 - 0.42*r**1.6, 0.35, 1)[..., None].astype(np.float32)
rng = np.random.default_rng(3)

def M_of(z, ang, dx, dy, cx=W/2, cy=H/2):
    M = cv2.getRotationMatrix2D((cx, cy), ang, z)
    M[0, 2] += dx + (W/2 - cx) * 0; M[1, 2] += dy
    return M
def warp(img, z, ang=0, dx=0, dy=0, cx=W/2, cy=H/2):
    return cv2.warpAffine(img, M_of(z, ang, dx, dy, cx, cy), (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
def mwarp(img, p, dp, n, cx=W/2, cy=H/2):
    """motion-blurred warp: average n samples from p-dp .. p (z, ang, dx, dy)"""
    if n <= 1 or max(abs(v) for v in dp) < 1e-4: return warp(img, *p, cx=cx, cy=cy)
    acc = np.zeros_like(img)
    for j in range(n):
        f = j/(n-1)
        acc += warp(img, *[a - d*f for a, d in zip(p, dp)], cx=cx, cy=cy)
    return acc / n

def grade(x):
    l = (0.299*x[...,0] + 0.587*x[...,1] + 0.114*x[...,2])[..., None]
    x = l + (x-l)*1.32
    s = x*x*(3-2*x); x = x*0.55 + s*0.45
    sh = (1-l)**2; hi = l**2
    x = x + sh*np.array([-0.025, 0.01, 0.045], np.float32) + hi*np.array([0.05, 0.015, -0.035], np.float32)
    x = np.clip(x, 0, 1)
    sm = cv2.GaussianBlur(cv2.resize(np.clip(x-0.66, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 6)
    return x + 0.5*cv2.resize(sm, (W, H))

def accent_frame(img, m, u, tl):
    """cutout accent. img graded float, m mask, u 0..1 progress, tl seconds since start"""
    pop = 1 - math.exp(-tl*18)                       # snap-in
    gray = (0.299*img[...,0] + 0.587*img[...,1] + 0.114*img[...,2])[..., None]
    bg = cv2.GaussianBlur(np.repeat(gray, 3, 2), (0, 0), 7) * 0.32
    bg = bg * np.array([1.25, 0.55, 0.7], np.float32)          # deep red-magenta bg
    bz = 1.0 + 0.12*u                                           # bg slow push (parallax)
    bg = warp(bg, bz)
    sz = 1.04 + 0.05*u + 0.05*(1-pop)                           # subject pops then drifts
    subj = warp(img, sz); mk = warp(m, sz)
    subj = np.clip(subj*1.12, 0, 1)
    # ghost echo trail
    for k, (zz, a) in enumerate([(1.10, 0.22), (1.18, 0.12)]):
        gz = sz*(1 + (zz-1)*(0.6 + 0.4*math.sin(tl*9)))
        gm = warp(m, gz)[..., None] * a
        bg = bg*(1-gm) + warp(img, gz)*np.array([1.0, 0.35, 0.9], np.float32)*gm
    # outline + glow
    mb = (mk > 0.5).astype(np.uint8)
    ring = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) - mb
    ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 1.0)
    glow = cv2.GaussianBlur(ring, (0, 0), 14) * (1.6 + 1.2*env(tl % 0.4644, 10))
    out = bg + glow[..., None]*np.array([1.0, 0.55, 0.95], np.float32)
    out = out*(1-ring[..., None]) + ring[..., None]
    mk3 = mk[..., None]
    out = out*(1-mk3) + subj*mk3
    return out*pop + img*(1-pop)

enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
    '-r',str(OFPS),'-i','-','-c:v','libx264','-preset','slow','-crf','16','-pix_fmt','yuv420p',OUT],
    stdin=subprocess.PIPE)

FRAMING = [1.0, 1.3, 1.08, 1.45]       # hard re-framing on every beat -> fast-cut feel
FRAME_CY = [0.50, 0.42, 0.45, 0.46]    # where the tight shots look (fraction of H) per scene
TD = 0.12                               # transition half-length
nout = int(round(TOTAL*OFPS))
for k in range(nout):
    t = k / OFPS
    acc_now = next((a for a in ACCENTS if a[0] <= t < a[1]), None)
    if t >= DUR or acc_now:
        st, en, srct, mname = (DUR, TOTAL, DUR-1/SFPS, OUTRO_MASK) if t >= DUR else acc_now
        img = grade(sf(srct).astype(np.float32)/255)
        tl = t - st; u = tl/(en-st)
        y = accent_frame(img, MASKS[mname], u, tl)
        if t >= DUR:
            y = y*(1 - max(0, (tl-0.7)/(TAIL-0.7))**1.4)
        sh = 22*env(tl, 9)
        y = warp(y, 1.0, 1.5*env(tl, 9)*math.sin(t*70), sh*math.sin(t*95), sh*math.cos(t*81))
        ca = 0.012*env(tl, 6) + 0.004
        y = np.dstack([warp(y[...,0], 1+ca), y[...,1], warp(y[...,2], 1-ca)])
        y = y + 0.85*env(tl, 16)
    else:
        s0, s1 = remap(t), remap(min(t+0.5/OFPS, DUR-1e-3))
        span = max(s1-s0, 0); n = int(min(max(span*SFPS, 1), 8))
        x = sum(sf(s0 + span*j/n).astype(np.float32) for j in range(n)) / (255.0*n)

        bi = beat_index(t); sc = scene(t)
        eb = env(since(t, BEATS), 9); db = env(since(t, BEATS[::4]), 6)
        z = FRAMING[bi % 4] if bi >= 0 else 1.0
        cy = H*FRAME_CY[sc]
        z += 0.05*eb + 0.06*db
        ang = 0.8*db*math.sin(t*47) + (1.5 if bi % 4 == 3 else 0)
        sh = 9*db + 5*eb
        dx, dy = sh*math.sin(t*97), sh*math.cos(t*83)
        dp = [0.035*eb, 0, 0, 0]; nb = 4 if eb > 0.3 else 1

        # ---- fast transitions around cuts
        for c, fx in zip(CUTS, CUT_FX):
            if c - TD <= t < c + TD:
                q = ((t-(c-TD))/TD)**2 if t < c else (1-(t-c)/TD)**2
                side = -1 if t < c else 1
                if fx == 'zoom':
                    z *= 1 + 1.6*q; dp = [0.35*q*z*(1 if t < c else -1), 0, 0, 0]
                elif fx == 'whip':
                    dx += side*q*W*0.9
                    dp = [0, 0, -q*W*0.35, 0]
                elif fx == 'spin':
                    ang += side*q*80; z *= 1 + 0.35*q; dp = [0, -q*22, 0, 0]
                nb = 8
        y = mwarp(x, (z, ang, dx, dy), dp, nb, cy=cy)
        hit = max(eb*0.5, db)
        ca = 0.004 + 0.016*hit
        y = np.dstack([warp(y[...,0], 1+ca, cy=cy), y[...,1], warp(y[...,2], 1-ca, cy=cy)])
        y = grade(y)
        flash = 0.14*env(since(t, BEATS[::4]), 16)
        for c in CUTS:
            if abs(t - c) < 1/OFPS*1.01: flash += 0.7
        if t < 0.2: flash += 1 - t/0.2
        # one-frame glitch invert on a couple of hits
        if any(abs(t - g) < 0.5/OFPS for g in (2.76, 9.68)): y = 1 - y
        y = y + flash
    y = y*VIG + cv2.resize(rng.normal(0, 0.035, (H//2, W//2)).astype(np.float32), (W, H))[..., None]
    enc.stdin.write((np.clip(y, 0, 1)*255).astype(np.uint8).tobytes())
    if k % 60 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
