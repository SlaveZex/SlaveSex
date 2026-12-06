"""Car-meet edit v3: music of clip B, car fly-through (forward/back) with 2.5D parallax, SAM-quality outlines."""
import subprocess, sys, math, numpy as np, cv2
from scipy.interpolate import PchipInterpolator

D = '/tmp/claude-0/s/415721187842/scratchpad/v2/'
OUT = sys.argv[1]
W, H, FPS = 720, 1280, 60
G = [0.07,0.46,0.86,1.28,1.67,2.07,2.46,2.88,3.27,3.67,4.06,4.48,4.88,5.29,5.69,6.11,6.5,6.9,7.31,7.71,8.13,8.52,
     8.92,9.33,9.73,10.15,10.54,10.94,11.33,11.75,12.14,12.52,12.93,13.33,13.75]
P = G[::2]
END = 14.0; CLIMAX = 12.93
# kind: fwd/back/boom = car fly shots on clip A, sync = dancer at original time, jump = climax
SHOTS = [
 (0.00, 0.86, 'A', 'fwd',  [(0, 12.7), (1, 13.5)]),
 (0.86, 1.67, 'A', 'back', [(0, 10.45), (1, 11.2)]),
 (1.67, 2.48, 'B', 'sync', None),
 (2.48, 3.27, 'A', 'fwd',  [(0, 7.6), (1, 8.4)]),
 (3.27, 4.06, 'B', 'sync', None),
 (4.06, 4.88, 'A', 'boom', [(0, 16.0), (0.5, 16.4), (1, 16.05)]),
 (4.88, 5.69, 'B', 'sync', None),
 (5.69, 6.50, 'A', 'back', [(0, 18.9), (1, 19.7)]),
 (6.50, 7.31, 'B', 'sync', None),
 (7.31, 8.13, 'A', 'boom', [(0, 14.9), (0.5, 15.5), (1, 14.95)]),
 (8.13, 8.92, 'B', 'sync', None),
 (8.92, 9.73, 'A', 'fwd',  [(0, 11.5), (1, 12.3)]),
 (9.73, 10.54, 'B', 'sync', None),
 (10.54, 10.94, 'A', 'back', [(0, 9.9), (1, 10.3)]),
 (10.94, 11.33, 'B', 'sync', None),
 (11.33, 11.75, 'A', 'fwd',  [(0, 5.5), (1, 5.9)]),
 (11.75, 12.14, 'B', 'sync', None),
 (12.14, 12.35, 'A', 'fwd',  [(0, 17.05), (1, 17.25)]),
 (12.35, 12.52, 'B', 'sync', None),
 (12.52, 12.73, 'A', 'fwd',  [(0, 12.98), (1, 13.18)]),
 (12.73, 12.93, 'B', 'sync', None),
 (12.93, END, 'B', 'jump', [(0, 9.05), (0.28, 9.4), (1, 9.7)]),
]
ramps = []
for a, b, c, kind, kp in SHOTS:
    if kind == 'sync': ramps.append(lambda u, a=a, b=b: a+(b-a)*u); continue
    us, ss = zip(*kp)
    ramps.append(PchipInterpolator(us, ss) if len(kp) > 2 else (lambda u, s0=ss[0], s1=ss[1]: s0+(s1-s0)*u))

need = {'A': set(), 'B': set()}
for (a, b, c, kind, kp), rp in zip(SHOTS, ramps):
    for k in range(int((b-a)*FPS)+3):
        s = float(rp(min(k/((b-a)*FPS), 1.0)))
        for d in range(-3, 30): need[c].add(max(int(round(s*FPS))-d, 0))
def load(path, want):
    cap = cv2.VideoCapture(path); fr = {}; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i in want: fr[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    return fr, i
FR, NF = {}, {}
for c, fn in (('A', 'A60.mp4'), ('B', 'B60.mp4')): FR[c], NF[c] = load(D+fn, need[c])
SAMM = {}
for c in 'AB':
    z = np.load(D+f'sam{c}.npz'); SAMM[c] = (z['idx'], z['m'], z['box'])

def raw_mask(c, i):
    idx, M, _ = SAMM[c]; j = np.searchsorted(idx, i)
    lo = j-1 if j > 0 else None; hi = j if j < len(idx) else None
    if hi is not None and idx[hi] == i: return M[hi].astype(np.float32)/255
    if lo is not None and hi is not None and idx[hi]-idx[lo] <= 4:
        w = (i-idx[lo])/(idx[hi]-idx[lo]); return (M[lo]*(1-w)+M[hi]*w).astype(np.float32)/255
    for k in (lo, hi):
        if k is not None and abs(idx[k]-i) <= 3: return M[k].astype(np.float32)/255
    return None
MC = {}
def mask(c, i):
    key = (c, i)
    if key in MC: return MC[key]
    acc, ws = 0, 0
    for d, w in ((-2, 0.25), (0, 0.5), (2, 0.25)):        # temporal smoothing kills edge flicker
        m = raw_mask(c, i+d)
        if m is not None: acc = acc+m*w; ws += w
    if ws == 0: MC[key] = None; return None
    m = cv2.GaussianBlur(acc/ws, (0, 0), 1.6)                # smooth, antialiased contour
    m = np.clip((m-0.5)*3+0.5, 0, 1)
    if len(MC) > 200: MC.clear()
    MC[key] = m; return m
def box(c, i):
    idx, _, B = SAMM[c]; j = int(np.argmin(np.abs(idx-i))); return B[j] if abs(idx[j]-i) < 30 else None

def frame(c, s):
    i = min(max(int(round(s*FPS)), 0), NF[c]-1)
    while i not in FR[c] and i > 0: i -= 1
    return FR[c][i].astype(np.float32)/255, i

def clamp01(x): return min(max(x, 0.0), 1.0)
def ease_in(x): x = clamp01(x); return x**3
def ease_out(x): x = clamp01(x); return 1-(1-x)**3
def ease_io(x): x = clamp01(x); return x*x*(3-2*x)
def punch(dt, rise=55, fall=8): return (1-math.exp(-dt*rise))*math.exp(-dt*fall) if dt >= 0 else 0.0
def spring(dt, f=3.0, k=6.0): return math.exp(-dt*k)*math.sin(2*math.pi*f*dt) if dt >= 0 else 0.0
def shot_at(t):
    for i, s in enumerate(SHOTS):
        if s[0] <= t < s[1]: return i
    return len(SHOTS)-1

def fly_zoom(kind, u):
    if kind == 'fwd': return 1.0+0.75*u**2.4                 # accelerate INTO the car
    if kind == 'back': return 1.75-0.75*ease_out(u)          # fly OUT of the car
    if kind == 'boom': return 1.0+0.4*math.sin(math.pi*u)    # in and back out (boomerang)
    return 1.0

def camera(t):
    """global camera on top of shot motion: zoom, angle, dx, dy"""
    z, ang, dx, dy = 1.0, 0.0, 0.0, 0.0
    i = shot_at(t); a, b, c, kind, _ = SHOTS[i]
    for k, g in enumerate(G):
        dt = t-g
        if 0 <= dt < 0.9:
            strong = k % 2 == 0; sg = 1 if (k//2) % 2 else -1
            z += (0.05 if strong else 0.018)*punch(dt)
            ang += (1.1 if strong else 0.3)*sg*spring(dt)
            dx += (9 if strong else 3)*sg*spring(dt, 2.6, 5)
    for hit, amp in ((0.07, 1.0), (CLIMAX, 1.3)):           # bass hits: impact shake
        dd = t-hit
        if 0 <= dd < 0.7:
            e = math.exp(-dd*7); dx += 22*amp*e*math.sin(dd*90); dy += 16*amp*e*math.cos(dd*77)
            ang += 2*amp*e*math.sin(dd*60); z += 0.1*amp*punch(dd, 60, 5)
    if kind == 'sync':                                       # entering dancer shot: carry the momentum
        prev = SHOTS[i-1][3] if i > 0 else ''
        u = (t-a)/0.16
        if u < 1:
            if prev in ('fwd', 'boom'): z *= 1+0.35*(1-ease_out(u))
            else: ang += 8*(1-ease_out(u)); z *= 1+0.15*(1-ease_out(u))
        z *= 1+0.04*ease_io((t-a)/(b-a))
    if kind == 'jump': z *= 1.0+0.12*ease_out((t-a)/(b-a))
    return z, ang, dx, dy

def cover(z, ang, dx, dy):
    a = math.radians(abs(ang)); n = max(math.cos(a)+(H/W)*math.sin(a), 1+2*abs(dx)/W, 1+2*abs(dy)/H)
    return max(z, n*1.01)
def M_of(z, ang, dx, dy, cx=W/2, cy=H/2):
    M = cv2.getRotationMatrix2D((cx, cy), ang, z); M[0, 2] += dx; M[1, 2] += dy; return M
def warpM(img, M): return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)
VIG = np.clip(1.08-0.3*rr**2.0, 0.55, 1)[..., None].astype(np.float32)
rng = np.random.default_rng(5)
def grade(x):
    l = (0.2126*x[..., 0]+0.7152*x[..., 1]+0.0722*x[..., 2])[..., None]
    x = l+(x-l)*1.1
    x = np.clip(x*0.92-0.015, 0, 1); s = x*x*(3-2*x); x = x*0.55+s*0.45
    x = x+(1-l)**3*np.array([-0.012, 0.004, 0.03], np.float32)
    r = np.clip(x[..., 0]-np.maximum(x[..., 1], x[..., 2])-0.08, 0, 1); x[..., 0] += r*0.35; x[..., 1] -= r*0.08
    x = np.where(x > 0.82, 0.82+(x-0.82)*0.55, x)
    bl = cv2.GaussianBlur(x, (0, 0), 1.1); x = x+(x-bl)*0.5
    sm = cv2.GaussianBlur(cv2.resize(np.clip(x-0.6, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 7)
    return x+0.35*cv2.resize(sm, (W, H))

def outline(img, m, col_in, col_out, amt, w_in=2.0, w_out=2.6):
    """clean antialiased two-tone stroke from a smooth mask via distance field"""
    inside = (m > 0.5).astype(np.uint8)
    d = cv2.distanceTransform(1-inside, cv2.DIST_L2, 5)+(0.5-np.clip(m, 0, 1))*1.0   # sub-pixel-ish
    a_in = np.clip(w_in+0.5-d, 0, 1)*np.clip(d+0.5, 0, 1)
    a_out = np.clip(w_in+w_out+0.5-d, 0, 1)*np.clip(d-w_in+0.5, 0, 1)
    glow = cv2.GaussianBlur(a_out, (0, 0), 8)
    a_in, a_out, glow = a_in[..., None]*amt, a_out[..., None]*amt, glow[..., None]*amt
    ci, co = np.array(col_in, np.float32), np.array(col_out, np.float32)
    img = img+glow*co*0.7
    img = img*(1-a_out)+a_out*co
    return img*(1-a_in)+a_in*ci

def shot_image(t, si, s):
    a, b, c, kind, _ = SHOTS[si]; u = clamp01((t-a)/(b-a))
    f, idx = frame(c, s); img = grade(f)
    if c == 'A':
        m = mask('A', idx); bx = box('A', idx)
        zf = fly_zoom(kind, u)
        if bx is not None: cx, cy = (bx[0]+bx[2])/2, (bx[1]+bx[3])/2
        else: cx, cy = W/2, H*0.6
        cx = 0.6*cx+0.4*W/2; cy = 0.6*cy+0.4*H/2
        bg = warpM(img, M_of(zf, 0, 0, 0, cx, cy))
        if m is not None:
            zc = zf*(1+0.14*(zf-1)/0.75)                     # car moves closer faster than the world -> depth
            Mc = M_of(zc, 0, 0, 0, cx, cy)
            car = warpM(img, Mc); mc = warpM(m, Mc)
            if bx is not None and bx[0] > 6 and bx[2] < W-6:   # only outline fully visible cars
                car = outline(car, mc, (1, 1, 1), (1.0, 0.15, 0.2), 0.85, 1.6, 2.0)
            r = cv2.dilate((mc > 0.02).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
            r = cv2.GaussianBlur(r, (0, 0), 6)[..., None]
            sh = bg*(1-0.35*r)                                # soft contact shadow behind the car layer
            mc3 = np.clip(cv2.GaussianBlur(mc, (0, 0), 0.8)*1.0, 0, 1)
            # car mask with outline region included
            ring = np.clip(cv2.dilate(mc, np.ones((9, 9), np.uint8)), 0, 1)[..., None]
            return sh*(1-ring)+car*ring
        return bg
    m = mask('B', idx)
    if m is not None:
        if kind == 'jump' and u > 0.08:
            for lag, al, col in ((18, 0.25, (1.0, 0.15, 0.2)), (10, 0.38, (1.0, 0.4, 0.45))):
                fp, ip = frame('B', s-lag/FPS); mp = mask('B', ip)
                if mp is not None:
                    a3 = (mp*(1-m))[..., None]*al
                    img = img*(1-a3)+np.clip(grade(fp)*np.array(col, np.float32)*1.5, 0, 1)*a3
        pb = max(punch(t-g, 60, 9) for g in G)
        amt = 1.0 if kind == 'jump' else 0.8+0.2*pb
        img = outline(img, m, (1, 1, 1), (1.0, 0.15, 0.2), amt)
    return img

enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                        '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', OUT], stdin=subprocess.PIPE)
SH = 0.5/FPS
nout = int(END*FPS)
KR = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(nout)
for k in KR:
    t = k/FPS; si = shot_at(t); a, b, c, kind, _ = SHOTS[si]
    # sub-frame samples for motion blur: shot motion (fly) + source motion + camera
    def zf_at(tt): return fly_zoom(kind, clamp01((tt-a)/(b-a)))
    c0, c1 = camera(t), camera(t+SH)
    speed = abs(c1[0]-c0[0])*900+abs(c1[1]-c0[1])*25+(abs(c1[2]-c0[2])+abs(c1[3]-c0[3]))*0.6+abs(zf_at(t+SH)-zf_at(t))*900
    ns = int(min(max(1, speed), 10))
    acc = 0
    for j in range(ns):
        tt = t+SH*j/max(ns-1, 1); u = clamp01((tt-a)/(b-a))
        img = shot_image(min(tt, b-1e-4), si, float(ramps[si](u)))
        z, ang, dx, dy = camera(tt)
        acc = acc+warpM(img, M_of(cover(z, ang, dx, dy), ang, dx, dy))
    y = acc/ns
    ca = min(speed, 14)/14*0.008+sum(0.014*math.exp(-(t-h)*5) for h in (0.07, CLIMAX) if t >= h)
    if ca > 0.0008:
        R = cv2.warpAffine(y[..., 0], cv2.getRotationMatrix2D((W/2, H/2), 0, 1+ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        B = cv2.warpAffine(y[..., 2], cv2.getRotationMatrix2D((W/2, H/2), 0, 1-ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        y = np.dstack([R, y[..., 1], B])
    fl = sum(amp*math.exp(-(t-h)*14) for h, amp in ((0.0, 0.9), (CLIMAX, 1.0)) if t >= h)
    fl += sum(0.12*math.exp(-(t-g)*14) for g in P if t >= g)
    if fl > 0.005:
        sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
        y = y*(1+fl*0.5)+cv2.resize(sm, (W, H))*fl*0.8
    if t > END-0.05: y = y*0
    y = y*VIG+cv2.resize(rng.normal(0, 0.018, (H//2, W//2)).astype(np.float32), (W, H))[..., None]
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 120 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
