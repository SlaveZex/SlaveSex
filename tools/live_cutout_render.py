import subprocess, sys, math, glob, os, numpy as np, cv2

SRC, OUT, ACC, LIVE = sys.argv[1:5]
W, H, SFPS, OFPS = 720, 1280, 60, 30
BEATS = [0.07,0.46,0.93,1.39,1.86,2.3,2.76,3.23,3.69,4.16,4.6,5.06,5.53,5.99,6.46,6.9,7.36,
         7.83,8.29,8.75,9.22,9.68,10.15,10.59,11.05,11.52,11.98,12.45,12.91,13.37,13.84,14.3,14.76]
CUTS = [3.967, 7.633, 11.167]
CUT_FX = ['zoom', 'whip', 'spin']
DUR, TAIL = 15.1667, 1.6
TOTAL = DUR + TAIL
ACCENTS = [(0.93, 1.86), (5.53, 6.46), (12.91, 13.84)]       # live cutout windows
GRIDS = [(9.22, 9.68, 2), (9.68, 10.15, 3)]                   # split-screen beats in scene 3
STUTTER = [3.23, 10.59, 14.3]                                 # 2-frame stutter repeats
INSERTS = [(c - 0.30, c + 0.45) for c in CUTS]                # flash-forward preview frames

raw = subprocess.run(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'],
                     stdout=subprocess.PIPE).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); N = len(F)

def clean_mask(m):
    m = cv2.resize(m.astype(np.float32)/255, (W, H))
    m = np.clip((m-0.35)/0.3, 0, 1)
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8))
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 4000: keep[lab == i] = 1
    m = m*cv2.dilate(keep, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), 1.2)
LM = {}
for f in sorted(glob.glob(f'{LIVE}/m_*.png')):
    LM[int(os.path.basename(f)[2:7])/1000] = clean_mask(cv2.imread(f, cv2.IMREAD_GRAYSCALE))
LKEYS = np.array(sorted(LM))
OUTRO_M = clean_mask(cv2.imread(f'{ACC}/m_15.1.png', cv2.IMREAD_GRAYSCALE))
def mask_at(s):
    i = int(np.argmin(np.abs(LKEYS - s))); return LM[LKEYS[i]] if abs(LKEYS[i]-s) < 0.05 else None

bounds = [0.0] + BEATS[::2]
bounds = [b for b in bounds if all(abs(b-c) > 0.15 for c in CUTS)] + CUTS + [DUR]
bounds = sorted(set(round(b, 3) for b in bounds))
def remap(t):
    if t >= DUR: return DUR - 1/SFPS
    for b in STUTTER:                     # stutter: replay 2 frames twice
        if b <= t < b + 0.2: return b + ((t-b) % 0.1)*0.7
    for a, b in zip(bounds, bounds[1:]):
        if a <= t < b:
            L = b-a; A = 0.72 if L > 0.45 else (0.45 if L > 0.25 else 0.0)
            u = (t-a)/L
            return a + L*(u - A*math.sin(2*math.pi*u)/(2*math.pi))
    return t
def sf(s): return F[min(max(int(round(s*SFPS)), 0), N-1)]
def since(t, arr):
    p = [x for x in arr if x <= t+1e-6]; return t-p[-1] if p else 99.0
def env(dt, k): return math.exp(-dt*k) if dt < 50 else 0.0
def beat_index(t): return max([i for i, b in enumerate(BEATS) if b <= t+1e-6], default=-1)
def scene(t): return sum(1 for c in CUTS if c <= t)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r = np.sqrt(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)
VIG = np.clip(1.15-0.42*r**1.6, 0.35, 1)[..., None].astype(np.float32)
rng = np.random.default_rng(3)

def warp(img, z, ang=0, dx=0, dy=0, cx=W/2, cy=H/2):
    M = cv2.getRotationMatrix2D((cx, cy), ang, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def mwarp(img, p, dp, n, cy):
    if n <= 1 or max(abs(v) for v in dp) < 1e-4: return warp(img, *p, cy=cy)
    acc = np.zeros_like(img)
    for j in range(n):
        f = j/(n-1); acc += warp(img, *[a-d*f for a, d in zip(p, dp)], cy=cy)
    return acc/n

def grade(x):
    l = (0.299*x[...,0]+0.587*x[...,1]+0.114*x[...,2])[..., None]
    x = l+(x-l)*1.32; s = x*x*(3-2*x); x = x*0.55+s*0.45
    x = x + (1-l)**2*np.array([-0.025, 0.01, 0.045], np.float32) + l**2*np.array([0.05, 0.015, -0.035], np.float32)
    x = np.clip(x, 0, 1)
    sm = cv2.GaussianBlur(cv2.resize(np.clip(x-0.66, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 6)
    return x + 0.5*cv2.resize(sm, (W, H))

PALETTES = [  # (bg tint, outline glow, ghost tint)
    (np.array([1.25, 0.5, 0.7], np.float32), np.array([1.0, 0.5, 0.95], np.float32), np.array([1.0, 0.3, 0.9], np.float32)),
    (np.array([0.45, 0.75, 1.3], np.float32), np.array([0.4, 0.9, 1.0], np.float32), np.array([0.3, 0.8, 1.0], np.float32)),
]
def cutout(img, m, tl, bi, ghosts):
    """live cutout: dim+tinted blurred bg, outline glow, motion-trail ghosts of past frames"""
    bgt, glc, ght = PALETTES[bi % 2]
    gray = (0.299*img[...,0]+0.587*img[...,1]+0.114*img[...,2])[..., None]
    bg = cv2.GaussianBlur(np.repeat(gray, 3, 2), (0, 0), 6)*0.33*bgt
    bg = warp(bg, 1.06 + 0.04*math.sin(tl*3))
    for gimg, gm, a in ghosts:                      # motion trail
        g = gm[..., None]*a; bg = bg*(1-g) + gimg*ght*g
    mb = (m > 0.5).astype(np.uint8)
    ring = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) - mb
    ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 1.0)
    pulse = 1.5 + 1.4*env(since(tl + ACC_T0, BEATS), 10)
    glow = cv2.GaussianBlur(ring, (0, 0), 13)*pulse
    out = bg + glow[..., None]*glc
    out = out*(1-ring[..., None]) + ring[..., None]
    m3 = m[..., None]
    return out*(1-m3) + np.clip(img*1.1, 0, 1)*m3

def grid(img, n, t):
    """n x n split screen with per-cell time offsets / tints"""
    cw, ch = W//n, H//n
    out = np.zeros_like(img)
    for i in range(n):
        for j in range(n):
            k = i*n + j
            src = img if k == 0 else grade(sf(remap(t) - 0.035*k).astype(np.float32)/255)
            cell = cv2.resize(src, (cw, ch), interpolation=cv2.INTER_AREA)
            if (i+j) % 2: cell = cell*np.array([1.15, 0.7, 1.1], np.float32)
            if n == 3 and k == 4: cell = np.clip(cell*1.25, 0, 1)
            out[i*ch:(i+1)*ch, j*cw:(j+1)*cw] = cell
    out[H - H % n:] = 0
    lines = np.zeros((H, W), np.float32)
    for q in range(1, n): lines[:, q*cw-2:q*cw+2] = 1; lines[q*ch-2:q*ch+2, :] = 1
    return out*(1-lines[..., None]) + lines[..., None]*0.95

enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
    '-r',str(OFPS),'-i','-','-c:v','libx264','-preset','slow','-crf','16','-pix_fmt','yuv420p',OUT],
    stdin=subprocess.PIPE)

FRAMING = [1.0, 1.3, 1.08, 1.45]
FRAME_CY = [0.50, 0.42, 0.45, 0.46]
TD = 0.12
ACC_T0 = 0.0
nout = int(round(TOTAL*OFPS))
KR = [int(v) for v in os.environ.get("KR","").split(",") if v]
for k in (KR or range(nout)):
    t = k/OFPS
    if t >= DUR:                                   # outro: frozen last frame as cutout, zoom out + fade
        tl = t-DUR
        img = grade(sf(DUR).astype(np.float32)/255)
        ACC_T0 = DUR
        y = cutout(img, OUTRO_M, tl, 0, [])
        y = warp(y, 1.2 - 0.2*(1-math.exp(-tl*2.5)) + 0.1*env(tl, 5), 3*env(tl, 5)*math.sin(t*40),
                 30*env(tl, 5)*math.sin(t*95), 30*env(tl, 5)*math.cos(t*81))
        y = y*(1 - max(0, (tl-0.7)/(TAIL-0.7))**1.4) + 0.9*env(tl, 14)
    else:
        s0 = remap(t)
        ins = next((x for x in INSERTS if x[0] <= t < x[0] + 2/OFPS), None)
        if ins: s0 = ins[1]
        s1 = remap(min(t+0.5/OFPS, DUR-1e-3)) if not ins else s0
        span = max(s1-s0, 0); n = int(min(max(span*SFPS, 1), 8))
        x = sum(sf(s0+span*j/n).astype(np.float32) for j in range(n))/(255.0*n)
        x = grade(x)

        bi = beat_index(t); sc = scene(t)
        eb = env(since(t, BEATS), 9); db = env(since(t, BEATS[::4]), 6)
        acc = next((a for a in ACCENTS if a[0] <= t < a[1]), None)
        if acc:
            m = mask_at(s0)
            if m is not None:
                ACC_T0 = acc[0]
                ghosts = []
                for lag, a in ((0.10, 0.45), (0.20, 0.25)):
                    gm = mask_at(remap(max(t-lag, acc[0])))
                    if gm is not None and t-lag >= acc[0]:
                        ghosts.append((grade(sf(remap(t-lag)).astype(np.float32)/255), gm, a))
                x = cutout(x, m, t-acc[0], bi, ghosts)
        g = next((gg for gg in GRIDS if gg[0] <= t < gg[1]), None)
        if g: x = grid(x, g[2], t)

        z = FRAMING[bi % 4] if bi >= 0 and not g else 1.0
        cy = H*FRAME_CY[sc]
        z += 0.05*eb + 0.06*db
        side = 1 if bi % 2 else -1
        ang = 0.8*db*math.sin(t*47) + (1.5*side if bi % 4 == 3 else 0) + 1.2*eb*side
        sh = 10*db + 7*eb
        dx, dy = sh*math.sin(t*97) + 10*eb*side, sh*math.cos(t*83)
        dp = [0.035*eb, 0, 0, 0]; nb = 4 if eb > 0.3 else 1
        if acc and t - acc[0] < 0.15:               # snap into accent
            e = env(t-acc[0], 14); z += 0.12*e; dp = [0.06*e, 0, 0, 0]; nb = 5
        for c, fx in zip(CUTS, CUT_FX):
            if c-TD <= t < c+TD:
                q = ((t-(c-TD))/TD)**2 if t < c else (1-(t-c)/TD)**2
                sd = -1 if t < c else 1
                if fx == 'zoom': z *= 1+1.6*q; dp = [0.35*q*z*(-sd), 0, 0, 0]
                elif fx == 'whip': dx += sd*q*W*0.9; dp = [0, 0, -q*W*0.35, 0]
                elif fx == 'spin': ang += sd*q*80; z *= 1+0.35*q; dp = [0, -q*22, 0, 0]
                nb = 8
        y = mwarp(x, (z, ang, dx, dy), dp, nb, cy)
        ca = 0.004 + 0.016*max(eb*0.5, db) + (0.012 if acc else 0)
        y = np.dstack([warp(y[...,0], 1+ca, cy=cy), y[...,1], warp(y[...,2], 1-ca, cy=cy)])
        flash = 0.14*env(since(t, BEATS[::4]), 16)
        for c in CUTS:
            if abs(t-c) < 1.01/OFPS: flash += 0.7
        for a in ACCENTS:
            if 0 <= t-a[0] < 1.01/OFPS or 0 <= t-a[1] < 1.01/OFPS: flash += 0.6
        if ins: flash += 0.35
        if t < 0.2: flash += 1 - t/0.2
        if any(abs(t-gl) < 0.5/OFPS for gl in (2.76, 9.68, 13.37)): y = 1-y
        y = y + flash
    y = y*VIG + cv2.resize(rng.normal(0, 0.035, (H//2, W//2)).astype(np.float32), (W, H))[..., None]
    enc.stdin.write((np.clip(y, 0, 1)*255).astype(np.uint8).tobytes())
    if k % 60 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
