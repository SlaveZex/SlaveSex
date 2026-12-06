"""Car-meet phonk edit: two sources, beat-locked cuts, speed ramps, drop with slow-mo + outline + echo."""
import subprocess, sys, math, numpy as np, cv2
from scipy.interpolate import PchipInterpolator

D = '/tmp/claude-0/s/415721187842/scratchpad/v2/'
OUT = sys.argv[1]
W, H, FPS = 720, 1280, 60
G = [0.09,0.53,0.98,1.42,1.83,2.25,2.67,3.09,3.51,3.92,4.37,4.78,5.2,5.62,6.04,6.48,6.92,7.34,7.76,8.17,
     8.59,9.01,9.43,9.85,10.26,10.68,11.1,11.52,11.94,12.35,12.77,13.19,13.61,14.02,14.44,14.88,15.33,15.74,
     16.16,16.58,17.0,17.41,17.83,18.27,18.69,19.11,19.53,19.95,20.37]
DROP = 9.43; END = 20.38
# (out_start, out_end, clip, [(u, src_t) keypoints], transition_in)
SHOTS = [
 (0.00, 2.25, 'A', [(0, 0.0), (1, 2.25)], 'fade'),
 (2.25, 3.51, 'A', [(0, 3.0), (1, 4.6)], 'whipL'),
 (3.51, 4.78, 'A', [(0, 7.6), (1, 8.95)], 'zoom'),
 (4.78, 5.62, 'B', [(0, 0.5), (1, 1.4)], 'flash'),
 (5.62, 6.48, 'B', [(0, 3.0), (1, 4.0)], 'whipR'),
 (6.48, 7.34, 'A', [(0, 12.75), (1, 13.6)], 'zoom'),
 (7.34, 7.76, 'B', [(0, 5.5), (1, 5.95)], 'cut'),
 (7.76, 8.17, 'A', [(0, 16.6), (1, 17.0)], 'cut'),
 (8.17, 8.59, 'B', [(0, 6.0), (1, 6.45)], 'cut'),
 (8.59, 9.01, 'A', [(0, 10.45), (1, 10.9)], 'cut'),
 (9.01, 9.22, 'B', [(0, 8.0), (1, 8.25)], 'cut'),
 (9.22, 9.43, 'A', [(0, 17.05), (1, 17.3)], 'cut'),
 # DROP: jump with ramp -> slow-mo at the peak -> fast out
 (9.43, 11.52, 'B', [(0, 9.0), (0.2, 9.42), (0.6, 9.72), (1, 11.45)], 'drop'),
 (11.52, 12.35, 'A', [(0, 14.9), (1, 15.95)], 'whipL'),
 (12.35, 13.19, 'B', [(0, 11.45), (1, 12.3)], 'zoom'),
 (13.19, 14.02, 'A', [(0, 18.9), (1, 19.75)], 'whipR'),
 (14.02, 14.88, 'B', [(0, 6.3), (1, 7.2)], 'spin'),
 (14.88, 15.74, 'A', [(0, 8.2), (1, 9.1)], 'zoom'),
 (15.74, 16.58, 'B', [(0, 7.3), (1, 8.2)], 'whipL'),
 (16.58, 17.41, 'A', [(0, 11.5), (1, 12.4)], 'flash'),
 (17.41, 18.27, 'B', [(0, 12.4), (1, 13.2)], 'whipR'),
 (18.27, 19.53, 'B', [(0, 13.0), (1, 14.0)], 'zoom'),
 (19.53, END, 'A', [(0, 19.35), (1, 20.35)], 'flash'),
]
CUTS = [s[0] for s in SHOTS[1:]]

def load(path, need):
    cap = cv2.VideoCapture(path); fr = {}; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i in need: fr[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    return fr, i
need = {'A': set(), 'B': set()}
ramps = []
for a, b, c, kp, _ in SHOTS:
    us, ss = zip(*kp); p = PchipInterpolator(us, ss) if len(kp) > 2 else (lambda u, s0=ss[0], s1=ss[1]: s0+(s1-s0)*u)
    ramps.append(p)
    for k in range(int((b-a)*FPS)+3):
        s = float(p(min(k/((b-a)*FPS), 1.0)))
        for d in (-2, -1, 0, 1, 2, 3, 4, 8, 14, 20): need[c].add(max(int(round(s*FPS))-d, 0))
FR = {}; NF = {}
for c, fn in (('A', 'A60.mp4'), ('B', 'B60.mp4')):
    FR[c], NF[c] = load(D+fn, need[c])
MZ = np.load(D+'maskB.npz'); MI = MZ['idx']; MM = MZ['m']
def maskB(i):
    j = int(np.argmin(np.abs(MI-i)))
    if abs(MI[j]-i) > 4: return None
    m = cv2.resize(MM[j], (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
    return m
def frame(c, s):
    i = min(max(int(round(s*FPS)), 0), NF[c]-1)
    while i not in FR[c] and i > 0: i -= 1
    return FR[c][i].astype(np.float32)/255, i

def clamp01(x): return min(max(x, 0.0), 1.0)
def ease_in(x): x = clamp01(x); return x**3
def ease_out(x): x = clamp01(x); return 1-(1-x)**3
def punch(dt, rise=50, fall=7): return (1-math.exp(-dt*rise))*math.exp(-dt*fall) if dt >= 0 else 0.0
def spring(dt, f=3.0, k=6.0): return math.exp(-dt*k)*math.sin(2*math.pi*f*dt) if dt >= 0 else 0.0

def shot_at(t):
    for i, s in enumerate(SHOTS):
        if s[0] <= t < s[1]: return i
    return len(SHOTS)-1

def camera(t):
    z, ang, dx, dy = 1.0, 0.0, 0.0, 0.0
    i = shot_at(t); a, b = SHOTS[i][0], SHOTS[i][1]
    z += 0.05*clamp01((t-a)/(b-a))                     # slow push per shot
    after = t >= DROP
    for k, g in enumerate(G):
        dt = t-g
        if 0 <= dt < 1.0:
            strong = after and k % 2 == 0
            z += (0.07 if strong else 0.025)*punch(dt)
            sg = 1 if k % 2 else -1
            ang += (1.4 if strong else 0.4)*sg*spring(dt)
            dx += (12 if strong else 3)*sg*spring(dt, 2.6, 5)
    dd = t-DROP                                          # drop impact shake
    if 0 <= dd < 0.6:
        e = math.exp(-dd*7); dx += 26*e*math.sin(dd*90); dy += 20*e*math.cos(dd*77); ang += 2.5*e*math.sin(dd*60); z += 0.12*punch(dd, 60, 5)
    # transitions: out of previous shot (last TD) and into next (first TD)
    for j, s in enumerate(SHOTS[1:], 1):
        c, fx = s[0], s[4]; TD = 0.13
        if c-TD <= t < c: u = ease_in((t-(c-TD))/TD); side = -1
        elif c <= t < c+TD*1.4: u = 1-ease_out((t-c)/(TD*1.4)); side = 1
        else: continue
        if fx == 'whipL': dx += side*-0.4*W*u*(-1); z *= 1+0.5*u
        elif fx == 'whipR': dx += side*0.4*W*u*(-1); z *= 1+0.5*u
        elif fx == 'zoom': z *= 1+0.8*u
        elif fx == 'spin': ang += side*40*u; z *= 1+0.4*u
    return z, ang, dx, dy

def cover(z, ang, dx, dy):
    a = math.radians(abs(ang)); need_ = max(math.cos(a)+(H/W)*math.sin(a), 1+2*abs(dx)/W, 1+2*abs(dy)/H)
    return max(z, need_*1.01)
def warp(img, z, ang, dx, dy, interp=cv2.INTER_LINEAR):
    M = cv2.getRotationMatrix2D((W/2, H/2), ang, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)
VIG = np.clip(1.08-0.3*rr**2.0, 0.55, 1)[..., None].astype(np.float32)
rng = np.random.default_rng(5)
def grade(x):
    l = (0.2126*x[..., 0]+0.7152*x[..., 1]+0.0722*x[..., 2])[..., None]
    x = l+(x-l)*1.1
    x = np.clip(x*0.92-0.015, 0, 1); s = x*x*(3-2*x); x = x*0.55+s*0.45     # darker, contrasty
    x = x+(1-l)**3*np.array([-0.012, 0.004, 0.03], np.float32)               # cool shadows
    r = np.clip(x[..., 0]-np.maximum(x[..., 1], x[..., 2])-0.08, 0, 1)        # push reds (tail lights, cars)
    x[..., 0] += r*0.35; x[..., 1] -= r*0.08
    x = np.where(x > 0.82, 0.82+(x-0.82)*0.55, x)
    bl = cv2.GaussianBlur(x, (0, 0), 1.1); x = x+(x-bl)*0.5
    sm = cv2.GaussianBlur(cv2.resize(np.clip(x-0.6, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 7)
    return x+0.35*cv2.resize(sm, (W, H))

def outline(img, m, col_in, col_out, amt):
    mb = (m > 0.5).astype(np.uint8)
    r1 = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))-mb
    r2 = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))-cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    r1 = cv2.GaussianBlur(r1.astype(np.float32), (0, 0), 0.7)[..., None]*amt
    r2 = cv2.GaussianBlur(r2.astype(np.float32), (0, 0), 0.9)[..., None]*amt
    glow = cv2.GaussianBlur(r2[..., 0], (0, 0), 9)[..., None]*amt
    img = img+glow*np.array(col_out, np.float32)*0.6
    img = img*(1-r2)+r2*np.array(col_out, np.float32)
    return img*(1-r1)+r1*np.array(col_in, np.float32)

enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                        '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', OUT], stdin=subprocess.PIPE)
SH = 0.5/FPS
nout = int(END*FPS)
for k in range(nout):
    t = k/FPS; i = shot_at(t); a, b, c, kp, fx = SHOTS[i]
    u0 = clamp01((t-a)/(b-a)); u1 = clamp01((t+SH-a)/(b-a))
    s0, s1 = float(ramps[i](u0)), float(ramps[i](u1))
    nsrc = int(min(max(abs(s1-s0)*FPS*1.5, 1), 5))
    img = 0; idx = 0
    for j in range(nsrc):
        f, idx = frame(c, s0+(s1-s0)*j/nsrc); img = img+f
    img = grade(img/nsrc)
    if c == 'B':
        m = maskB(idx)
        if m is not None:
            # echo trail during the slow-mo jump
            if fx == 'drop' and 0.1 < u0 < 0.75:
                for lag, al in ((14, 0.28), (8, 0.4)):
                    fp, ip = frame(c, s0-lag/FPS); mp = maskB(ip)
                    if mp is not None:
                        g = grade(fp)*np.array([1.0, 0.25, 0.3], np.float32)
                        a3 = (mp*(1-m))[..., None]*al
                        img = img*(1-a3)+np.clip(g*1.6, 0, 1)*a3
            amt = 1.0 if t >= DROP else 0.55
            # pulse on beats
            pb = max(punch(t-g, 60, 9) for g in G)
            img = outline(img, m, (1.0, 1.0, 1.0), (1.0, 0.12, 0.18), min(1.0, amt*(0.75+0.5*pb)))
    c0 = camera(t); c1 = camera(t+SH)
    speed = abs(c1[0]-c0[0])*900+abs(c1[1]-c0[1])*25+(abs(c1[2]-c0[2])+abs(c1[3]-c0[3]))*0.6
    ns = int(min(max(1, speed), 12))
    acc = 0
    for j in range(ns):
        z, ang, dx, dy = camera(t+SH*j/max(ns-1, 1)); acc = acc+warp(img, cover(z, ang, dx, dy), ang, dx, dy)
    y = acc/ns
    ca = min(speed, 14)/14*0.008 + (0.012*math.exp(-(t-DROP)*5) if t >= DROP else 0)
    if ca > 0.0008:
        R = cv2.warpAffine(y[..., 0], cv2.getRotationMatrix2D((W/2, H/2), 0, 1+ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        B = cv2.warpAffine(y[..., 2], cv2.getRotationMatrix2D((W/2, H/2), 0, 1-ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        y = np.dstack([R, y[..., 1], B])
    fl = 0.0
    for s in SHOTS:
        if s[4] in ('flash', 'drop'): fl += (0.9 if s[4] == 'drop' else 0.5)*math.exp(-max(t-s[0], 0)*16)*(t >= s[0])
    fl += sum(0.12*math.exp(-(t-g)*14) for g in G if t >= g and g >= DROP and G.index(g) % 2 == 0)
    if fl > 0.005:
        sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
        y = y*(1+fl*0.5)+cv2.resize(sm, (W, H))*fl*0.8
    if t < 0.15: y = y*ease_out(t/0.15)
    y = y*VIG+cv2.resize(rng.normal(0, 0.018, (H//2, W//2)).astype(np.float32), (W, H))[..., None]
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 120 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
