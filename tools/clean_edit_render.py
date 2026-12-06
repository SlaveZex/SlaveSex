"""Clean, premium-style dance edit renderer.
Principles: eased camera moves with spring physics, true camera motion blur (shutter sampling),
no exposed frame borders, restrained grade, few precise transitions, subtle subject spotlight."""
import subprocess, sys, math, glob, os, numpy as np, cv2

SRC, OUT, ACC, LIVE = sys.argv[1:5]
W, H, SFPS, OFPS = 720, 1280, 60, 60
BEATS = [0.07,0.46,0.93,1.39,1.86,2.3,2.76,3.23,3.69,4.16,4.6,5.06,5.53,5.99,6.46,6.9,7.36,
         7.83,8.29,8.75,9.22,9.68,10.15,10.59,11.05,11.52,11.98,12.45,12.91,13.37,13.84,14.3,14.76]
DOWN = BEATS[::4]
CUTS = [3.967, 7.633, 11.167]
DUR, TAIL = 15.1667, 1.5
TOTAL = DUR + TAIL
SPOT = [(0.93, 1.86), (5.53, 6.46), (12.91, 13.84)]

raw = subprocess.run(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'],
                     stdout=subprocess.PIPE).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); N = len(F)

def clean_mask(m):
    m = cv2.resize(m.astype(np.float32)/255, (W, H)); m = np.clip((m-0.35)/0.3, 0, 1)
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8))
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 4000: keep[lab == i] = 1
    return cv2.GaussianBlur(m*cv2.dilate(keep, np.ones((9, 9), np.uint8)), (0, 0), 2.0)
LM = {int(os.path.basename(f)[2:7])/1000: clean_mask(cv2.imread(f, cv2.IMREAD_GRAYSCALE))
      for f in glob.glob(f'{LIVE}/m_*.png')}
LK = np.array(sorted(LM))
def mask_at(s):
    i = int(np.argmin(np.abs(LK-s))); return LM[LK[i]] if abs(LK[i]-s) < 0.04 else None

# ---------- time: smooth velocity ramps anchored on every 2nd beat and on cuts
bounds = [0.0] + BEATS[::2]
bounds = sorted(set(round(b, 3) for b in [b for b in bounds if all(abs(b-c) > 0.15 for c in CUTS)] + CUTS + [DUR]))
def remap(t):
    if t >= DUR: return DUR - 1/SFPS
    for a, b in zip(bounds, bounds[1:]):
        if a <= t < b:
            L = b-a; A = 0.62 if L > 0.45 else (0.4 if L > 0.25 else 0.0)
            u = (t-a)/L
            return a + L*(u - A*math.sin(2*math.pi*u)/(2*math.pi))
    return t
def sf(s): return F[min(max(int(round(s*SFPS)), 0), N-1)]

# ---------- easing helpers
def clamp01(x): return min(max(x, 0.0), 1.0)
def ease_io(x): x = clamp01(x); return x*x*(3-2*x)
def ease_in(x): x = clamp01(x); return x**3
def ease_out(x): x = clamp01(x); return 1-(1-x)**3
def punch(dt, rise=45, fall=6.5):           # fast attack, smooth settle
    return (1-math.exp(-dt*rise))*math.exp(-dt*fall) if dt >= 0 else 0.0
def spring(dt, f=3.2, k=6.0):               # damped oscillation (organic shake)
    return math.exp(-dt*k)*math.sin(2*math.pi*f*dt) if dt >= 0 else 0.0

def camera(t):
    """returns zoom, angle(deg), dx, dy in px"""
    if t >= DUR:                              # outro: slow eased pull-back
        u = (t-DUR)/TAIL
        return 1.18 - 0.14*ease_out(u), -1.5*ease_out(u), 0.0, 0.0
    z, ang, dx, dy = 1.0, 0.0, 0.0, 0.0
    # slow push-in within each scene (ease in-out)
    starts = [0.0] + CUTS; ends = CUTS + [DUR]
    for a, b in zip(starts, ends):
        if a <= t < b: z += 0.07*ease_io((t-a)/(b-a))
    # intro reveal
    if t < 0.6: z += 0.25*(1-ease_out(t/0.6)); ang += -4*(1-ease_out(t/0.6))
    # beat punches: small every beat, strong on downbeats, alternate direction
    for i, b in enumerate(BEATS):
        dt = t-b
        if 0 <= dt < 1.2:
            strong = (i % 4 == 0)
            z += (0.075 if strong else 0.022)*punch(dt)
            sgn = 1 if (i//2) % 2 else -1
            ang += (1.6 if strong else 0.5)*sgn*spring(dt, 3.0, 5.5)
            dx += (14 if strong else 4)*sgn*spring(dt, 2.6, 5.0)
            dy += (8 if strong else 0)*spring(dt+0.04, 3.4, 6.0)
    # transitions
    c = CUTS[0]   # 1) zoom-through
    if c-0.28 <= t < c: z *= 1 + 0.9*ease_in((t-(c-0.28))/0.28)
    if c <= t < c+0.32: z *= 1 + 0.9*(1-ease_out((t-c)/0.32))
    c = CUTS[1]   # 2) whip pan (covered by zoom so no edges show)
    if c-0.2 <= t < c:
        u = ease_in((t-(c-0.2))/0.2); dx -= 0.32*W*u; z *= 1 + 0.7*u
    if c <= t < c+0.26:
        u = 1-ease_out((t-c)/0.26); dx += 0.32*W*u; z *= 1 + 0.7*u
    c = CUTS[2]   # 3) rotation spin
    if c-0.22 <= t < c: ang += 45*ease_in((t-(c-0.22))/0.22)
    if c <= t < c+0.3: ang -= 45*(1-ease_out((t-c)/0.3))
    return z, ang, dx, dy

def cover(z, ang, dx, dy):
    """minimum zoom so the rotated/shifted frame never shows borders"""
    a = math.radians(abs(ang))
    need = math.cos(a) + (H/W)*math.sin(a)
    need = max(need, 1 + 2*abs(dx)/W, 1 + 2*abs(dy)/H)
    return max(z, need*1.01)

def warp(img, z, ang, dx, dy):
    M = cv2.getRotationMatrix2D((W/2, H/2), ang, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)
VIG = np.clip(1.08 - 0.34*rr**2.0, 0.55, 1)[..., None].astype(np.float32)

def grade(x):
    # filmic: gentle S-curve, highlight roll-off, subtle split-tone, natural saturation
    l = (0.2126*x[...,0]+0.7152*x[...,1]+0.0722*x[...,2])[..., None]
    x = l + (x-l)*1.1
    x = np.clip((x*0.84 - 0.025)/0.975, 0, 1)                          # darker, deeper blacks
    x = x**1.12
    s = x*x*(3-2*x); x = x*0.7 + s*0.3
    x = x + (1-l)**3*np.array([-0.01, 0.004, 0.022], np.float32) + l**2*np.array([0.02, 0.008, -0.015], np.float32)
    x = np.where(x > 0.8, 0.8 + (x-0.8)*0.6, x)                     # roll-off
    bl = cv2.GaussianBlur(x, (0, 0), 1.2); x = x + (x-bl)*0.6        # crisp detail
    sm = cv2.GaussianBlur(cv2.resize(np.clip(x-0.6, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 8)
    return x + 0.26*cv2.resize(sm, (W, H))                           # soft bloom on lights

def spotlight(img, m, d):
    """subject stays natural, world around falls to dim, desaturated, soft; with faint rim light"""
    gray = (0.2126*img[...,0]+0.7152*img[...,1]+0.0722*img[...,2])[..., None]
    world = cv2.GaussianBlur(img*0.35 + gray*0.65, (0, 0), 3.5)*0.42
    mb = cv2.GaussianBlur(m, (0, 0), 5)
    rim = np.clip(mb - m, 0, 1)*1.6                                   # soft halo just outside the edge
    m3 = m[..., None]
    out = world*(1-m3) + img*m3 + rim[..., None]*np.array([0.85, 0.9, 1.0], np.float32)*0.35
    return img*(1-d) + out*d

enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
    '-r',str(OFPS),'-i','-','-c:v','libx264','-preset','slow','-crf','15','-pix_fmt','yuv420p',OUT],
    stdin=subprocess.PIPE)

SHUTTER = 0.5/OFPS     # 180 degrees
nout = int(round(TOTAL*OFPS))
prev_cam = camera(0)
for k in range(nout):
    t = k/OFPS
    # how fast is the camera moving -> number of motion-blur samples
    c0 = camera(t); c1 = camera(t+SHUTTER)
    speed = abs(c1[0]-c0[0])*900 + abs(c1[1]-c0[1])*25 + (abs(c1[2]-c0[2]) + abs(c1[3]-c0[3]))*0.6
    ns = int(min(max(2, speed), 14))
    if t < DUR:
        s0 = remap(t); s1 = remap(min(t+SHUTTER, DUR-1e-3))
        nsrc = int(min(max((s1-s0)*SFPS*2, 1), 6))
        img = sum(sf(s0+(s1-s0)*j/nsrc).astype(np.float32) for j in range(nsrc))/(255.0*nsrc)
    else:
        img = sf(DUR).astype(np.float32)/255
    img = grade(img)
    # spotlight accents (eased in/out)
    for a, b in SPOT:
        if a-0.02 <= t < b+0.15:
            d = ease_out((t-a)/0.1) * (1-ease_in((t-b)/0.15)) if t >= a else 0
            m = mask_at(remap(min(t, b-0.01)))
            if m is not None and d > 0.01: img = spotlight(img, m, d)
    if t >= DUR:
        m = mask_at(DUR) if False else None
    acc = np.zeros_like(img)
    for j in range(ns):
        tc = t + SHUTTER*j/max(ns-1, 1)
        z, ang, dx, dy = camera(tc)
        acc += warp(img, cover(z, ang, dx, dy), ang, dx, dy)
    y = acc/ns
    # subtle chromatic split only while the camera is moving fast
    ca = min(speed, 14)/14*0.006
    if ca > 0.0008:
        R = cv2.warpAffine(y[...,0], cv2.getRotationMatrix2D((W/2, H/2), 0, 1+ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        B = cv2.warpAffine(y[...,2], cv2.getRotationMatrix2D((W/2, H/2), 0, 1-ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        y = np.dstack([R, y[...,1], B])
    # exposure bloom at cuts (soft, not white-out)
    bloom = sum(0.32*math.exp(-abs(t-c)*22) for c in CUTS)
    if bloom > 0.01:
        sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
        y = y*(1+bloom*0.6) + cv2.resize(sm, (W, H))*bloom
    if t < 0.25: y = y*ease_out(t/0.25)                       # fade in from black
    if t >= DUR: y = y*(1-ease_in((t-DUR-0.3)/(TAIL-0.3)))     # fade out
    y = y*VIG
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 120 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
