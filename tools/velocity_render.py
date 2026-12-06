import subprocess, sys, numpy as np, cv2, math

SRC = sys.argv[1]; OUT = sys.argv[2]
W, H, SFPS, OFPS = 720, 1280, 60, 30
BEATS = [0.07,0.46,0.93,1.39,1.86,2.3,2.76,3.23,3.69,4.16,4.6,5.06,5.53,5.99,6.46,6.9,7.36,
         7.83,8.29,8.75,9.22,9.68,10.15,10.59,11.05,11.52,11.98,12.45,12.91,13.37,13.84,14.3,14.76]
CUTS = [3.967, 7.633, 11.167]
DUR = 15.1667
TAIL = 1.6  # freeze-frame outro
TOTAL = DUR + TAIL

# ---- load source frames
raw = subprocess.run(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'],
                     stdout=subprocess.PIPE).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
N = len(F)
print('frames', N, file=sys.stderr)

# ---- velocity time remap: segments anchored on every 2nd beat + scene cuts
bounds = [0.0] + BEATS[::2]
bounds = [b for b in bounds if all(abs(b-c) > 0.15 for c in CUTS)] + CUTS + [DUR]
bounds = sorted(set(round(b,3) for b in bounds))
def remap(t):
    if t >= DUR: return DUR - 1/SFPS
    for a, b in zip(bounds, bounds[1:]):
        if a <= t < b:
            L = b - a
            A = 0.82 if L > 0.45 else (0.5 if L > 0.25 else 0.0)
            u = (t - a) / L
            # speed = 1 - A cos(2πu): slow-mo on the beat, burst between beats
            return a + L * (u - A * math.sin(2*math.pi*u) / (2*math.pi))
    return t

def src_frame(s):
    i = min(max(int(round(s * SFPS)), 0), N-1)
    return F[i]

def last_before(t, arr):
    p = [x for x in arr if x <= t]
    return t - p[-1] if p else 99.0

def env(dt, k): return math.exp(-dt * k) if dt < 50 else 0.0

def scene_start(t):
    p = [0.0] + [c for c in CUTS if c <= t]
    return p[-1]

# ---- precomputed look
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r = np.sqrt(((xx - W/2)/(W/2))**2 + ((yy - H/2)/(H/2))**2)
VIG = np.clip(1.15 - 0.42 * r**1.6, 0.35, 1.0)[..., None].astype(np.float32)
rng = np.random.default_rng(7)

def warp(img, z, ang, dx, dy):
    M = cv2.getRotationMatrix2D((W/2, H/2), ang, z)
    M[0,2] += dx; M[1,2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def grade(x):
    # x float32 0..1 RGB
    l = (0.299*x[...,0] + 0.587*x[...,1] + 0.114*x[...,2])[..., None]
    x = l + (x - l) * 1.32                                  # saturation
    s = x*x*(3-2*x); x = x*0.55 + s*0.45                     # S-curve contrast
    sh = (1 - l)**2; hi = l**2
    x = x + sh * np.array([-0.025, 0.01, 0.045], np.float32)   # teal shadows
    x = x + hi * np.array([0.05, 0.015, -0.035], np.float32)   # warm highlights
    x = np.clip(x, 0, 1)
    # glow / bloom
    small = cv2.resize(np.clip(x - 0.66, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0,0), 6)
    x = x + 0.5 * cv2.resize(small, (W, H))
    return x

enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
    '-r',str(OFPS),'-i','-','-c:v','libx264','-preset','slow','-crf','16','-pix_fmt','yuv420p',OUT],
    stdin=subprocess.PIPE)

nout = int(round(TOTAL * OFPS))
for k in range(nout):
    t = k / OFPS
    outro = t >= DUR
    # --- motion blur: integrate source over half a frame of output time
    if not outro:
        s0, s1 = remap(t), remap(min(t + 0.5/OFPS, DUR - 1e-3))
        span = max(s1 - s0, 0)
        n = int(min(max(span * SFPS, 1), 8))
        acc = np.zeros((H, W, 3), np.float32)
        for j in range(n):
            acc += src_frame(s0 + span * j / n)
        x = acc / (255.0 * n)
    else:
        x = F[-1].astype(np.float32) / 255.0

    # --- envelopes
    eb = env(last_before(t, BEATS), 9)
    db = env(last_before(t, BEATS[::4]), 6)
    ec = env(last_before(t, CUTS), 7)
    eo = env(t - DUR, 5) if outro else 0.0
    hit = max(eb*0.5, db, ec)

    # --- camera: slow push-in per scene + punch on beat + shake
    ss = scene_start(t) if not outro else DUR
    push = 1.0 + 0.05 * min((t - ss) / 3.6, 1.0)
    z = push + 0.045*eb + 0.07*db + 0.16*ec
    if outro:
        z = 1.25 - 0.2 * (1 - math.exp(-(t-DUR)*2.5)) + 0.1*eo
    shake = 26*ec + 9*db + 30*eo
    dx = shake * math.sin(t*97.0) * (0.6 + 0.4*math.sin(t*13))
    dy = shake * math.cos(t*83.0)
    ang = 2.2*ec*math.sin(t*61) + 0.8*db*math.sin(t*47) + 3*eo*math.sin(t*40)

    # zoom blur on strong hits
    zb = 0.05*ec + 0.025*db + 0.06*eo
    if zb > 0.004:
        acc = np.zeros_like(x)
        for j in range(5):
            acc += warp(x, z*(1 + zb*j/4), ang, dx, dy)
        y = acc / 5
    else:
        y = warp(x, z, ang, dx, dy)

    # chromatic aberration (radial split)
    ca = 0.004 + 0.018*hit + 0.025*eo
    R = warp(y[...,0], 1+ca, 0, 0, 0); B = warp(y[...,2], 1-ca, 0, 0, 0)
    y = np.dstack([R, y[...,1], B])

    y = grade(y)

    if outro:  # fade to moody black & white
        p = min((t - DUR) / TAIL, 1.0)
        l = (0.299*y[...,0] + 0.587*y[...,1] + 0.114*y[...,2])[..., None]
        y = y*(1-p) + l*p
        y = y * (1 - max(0, (t - DUR - 0.6)/(TAIL-0.6))**1.5)

    # flashes
    flash = 0.95*env(last_before(t, CUTS), 14) + 0.18*env(last_before(t, BEATS[::4]), 16) + 0.9*eo**2
    if t < 0.25: flash += 1.0 - t/0.25            # flash-in intro
    y = y + flash

    y = y * VIG
    g = rng.normal(0, 0.035, (H//2, W//2)).astype(np.float32)
    y = y + cv2.resize(g, (W, H))[..., None]
    enc.stdin.write((np.clip(y, 0, 1) * 255).astype(np.uint8).tobytes())
    if k % 60 == 0: print(k, '/', nout, file=sys.stderr)
enc.stdin.close(); enc.wait()
