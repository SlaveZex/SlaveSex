"""Car-meet edit v4: ~27s (music of clip B extended in-beat), more dance, cinematic grade, no outlines,
volumetric cars (2.5D depth parallax from SAM masks + specular light sweep + contact shadow)."""
import subprocess, sys, math, numpy as np, cv2
from scipy.interpolate import PchipInterpolator

D = '/tmp/claude-0/s/415721187842/scratchpad/v2/'
OUT = sys.argv[1]
W, H, FPS = 720, 1280, 60
G0 = [0.07,0.46,0.86,1.28,1.67,2.07,2.46,2.88,3.27,3.67,4.06,4.48,4.88,5.29,5.69,6.11,6.5,6.9,7.31,7.71,8.13,8.52,
      8.92,9.33,9.73,10.15,10.54,10.94,11.33,11.75,12.14,12.52,12.93,13.33,13.75]
O2, O3 = 12.848, 12.836                  # music offsets of loop and tail in the output
G = [g for g in G0 if g < 12.93]+[g+O2 for g in G0 if 0.07 <= g < 12.93]+[g+O3 for g in G0 if g >= 12.93]
P = [g for i, g in enumerate(G0) if i % 2 == 0]
PO = [p for p in P if p < 12.93]+[p+O2 for p in P if p < 12.93]+[p+O3 for p in P if p >= 12.93]
HITS = [(0.07, 0.8), (0.07+O2, 1.2), (12.93+O3, 1.0)]
END = 26.82

SHOTS = []
def S(off, ma, mb, c, kind, kp=None, mirror=False):
    SHOTS.append((ma+off, mb+off, c, kind, kp, off, mirror))
# ---- part 1 (music 0 -> 12.93): dance <-> car reveals
S(0, 0.0, 1.67, 'B', 'sync')
S(0, 1.67, 2.48, 'A', 'fwd', [(0, 12.7), (1, 13.5)])
S(0, 2.48, 4.06, 'B', 'sync')
S(0, 4.06, 4.88, 'A', 'back', [(0, 10.45), (1, 11.2)])
S(0, 4.88, 6.50, 'B', 'sync')
S(0, 6.50, 7.31, 'A', 'boom', [(0, 16.0), (0.5, 16.4), (1, 16.05)])
S(0, 7.31, 8.92, 'B', 'sync')
S(0, 8.92, 9.73, 'A', 'fwd', [(0, 7.6), (1, 8.4)])
S(0, 9.73, 11.33, 'B', 'sync')
S(0, 11.33, 11.75, 'A', 'fwd', [(0, 5.5), (1, 5.9)])
S(0, 11.75, 12.14, 'B', 'sync')
S(0, 12.14, 12.35, 'A', 'fwd', [(0, 12.98), (1, 13.18)])
S(0, 12.35, 12.52, 'B', 'sync')
S(0, 12.52, 12.73, 'A', 'fwd', [(0, 19.0), (1, 19.2)])
S(0, 12.73, 12.93-0.012, 'B', 'sync')
# ---- part 2 (loop, music 0.07 -> 12.93): drop on the jump, the other half of the dance
S(O2, 0.07, 0.86, 'B', 'jump', [(0, 9.0), (0.3, 9.4), (1, 9.75)])
S(O2, 0.86, 1.67, 'A', 'back', [(0, 18.9), (1, 19.7)])
S(O2, 1.67, 4.06, 'B', 'sync', mirror=True)
S(O2, 4.06, 4.88, 'A', 'boom', [(0, 14.9), (0.5, 15.5), (1, 14.95)])
S(O2, 4.88, 7.31, 'B', 'sync', mirror=True)
S(O2, 7.31, 8.13, 'A', 'fwd', [(0, 11.5), (1, 12.3)])
S(O2, 8.13, 9.73, 'B', 'sync')
S(O2, 9.73, 10.54, 'A', 'back', [(0, 5.5), (1, 5.95)])
S(O2, 10.54, 11.33, 'B', 'sync')
S(O2, 11.33, 11.75, 'A', 'fwd', [(0, 12.98), (1, 13.4)])
S(O2, 11.75, 12.14, 'B', 'sync', mirror=True)
S(O2, 12.14, 12.35, 'A', 'fwd', [(0, 10.6), (1, 10.8)])
S(O2, 12.35, 12.52, 'B', 'sync')
S(O2, 12.52, 12.73, 'A', 'fwd', [(0, 16.1), (1, 16.3)])
S(O2, 12.73, 12.93, 'B', 'sync')
# ---- tail (music 12.93 -> 14): bass returns, final flex
S(O3, 12.93+O2-O3, 14.0, 'B', 'sync')
SHOTS[-1] = (SHOTS[-2][1], END, 'B', 'sync', None, O3, False)

ramps = []
for a, b, c, kind, kp, off, mir in SHOTS:
    if kind == 'sync': ramps.append(lambda u, a=a, b=b, off=off: a-off+(b-a)*u); continue
    us, ss = zip(*kp)
    ramps.append(PchipInterpolator(us, ss) if len(kp) > 2 else (lambda u, s0=ss[0], s1=ss[1]: s0+(s1-s0)*u))

need = {'A': set(), 'B': set()}
for (a, b, c, *_), rp in zip(SHOTS, ramps):
    for k in range(int((b-a)*FPS)+3):
        s = float(rp(min(k/((b-a)*FPS), 1.0)))
        for d in range(-3, 24): need[c].add(max(int(round(s*FPS))-d, 0))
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
YB = np.load(D+'maskB.npz'); YBI, YBM = YB['idx'], YB['m']        # coarse dancer masks (all frames) for framing
def dancer_cx(i):
    j = int(np.argmin(np.abs(YBI-i))); m = YBM[j]; xs = np.nonzero(m.max(0) > 128)[0]
    return (xs.mean()*2 if len(xs) else W/2)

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
    for d, w in ((-2, 0.25), (0, 0.5), (2, 0.25)):
        m = raw_mask(c, i+d)
        if m is not None: acc = acc+m*w; ws += w
    if ws == 0: MC[key] = None; return None
    m = np.clip((cv2.GaussianBlur(acc/ws, (0, 0), 1.6)-0.5)*3+0.5, 0, 1)
    if len(MC) > 120: MC.clear()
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

# car move: (global zoom, depth dolly, lateral orbit px)
def car_move(kind, u):
    if kind == 'fwd':  e = u**2.0;           return 1.0+0.45*e, 0.16*e, 28*(1-2*u)
    if kind == 'back': e = 1-ease_out(u);    return 1.0+0.45*e, 0.16*e, -28*(1-2*u)
    if kind == 'boom': e = math.sin(math.pi*u); return 1.0+0.25*e, 0.12*e, 34*math.cos(math.pi*u)
    return 1.0, 0.0, 0.0

def camera(t):
    z, ang, dx, dy = 1.0, 0.0, 0.0, 0.0
    i = shot_at(t); a, b, c, kind, kp, off, mir = SHOTS[i]
    for k, g in enumerate(G):
        dt = t-g
        if 0 <= dt < 0.9:
            strong = g in PO or any(abs(g-p) < 1e-6 for p in PO); sg = 1 if k % 4 < 2 else -1
            z += (0.045 if strong else 0.016)*punch(dt)
            ang += (1.0 if strong else 0.3)*sg*spring(dt)
            dx += (8 if strong else 2.5)*sg*spring(dt, 2.6, 5)
    for h, amp in HITS:
        dd = t-h
        if 0 <= dd < 0.7:
            e = math.exp(-dd*7); dx += 22*amp*e*math.sin(dd*90); dy += 16*amp*e*math.cos(dd*77)
            ang += 2*amp*e*math.sin(dd*60); z += 0.1*amp*punch(dd, 60, 5)
    if c == 'B' and kind == 'sync':
        prev = SHOTS[i-1][3] if i > 0 else ''
        u = (t-a)/0.16
        if u < 1 and i > 0:
            if prev in ('fwd', 'boom'): z *= 1+0.3*(1-ease_out(u))
            else: ang += 7*(1-ease_out(u)); z *= 1+0.12*(1-ease_out(u))
    return z, ang, dx, dy

def cover(z, ang, dx, dy):
    a = math.radians(abs(ang)); n = max(math.cos(a)+(H/W)*math.sin(a), 1+2*abs(dx)/W, 1+2*abs(dy)/H)
    return max(z, n*1.01)
def M_of(z, ang, dx, dy, cx=W/2, cy=H/2):
    M = cv2.getRotationMatrix2D((cx, cy), ang, z); M[0, 2] += dx; M[1, 2] += dy; return M
def warpM(img, M): return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)
VIG = np.clip(1.1-0.34*rr**2.0, 0.5, 1)[..., None].astype(np.float32)
rng = np.random.default_rng(5)

def grade(x):
    """cinematic: matte blacks, teal shadows / warm highlights, rich reds, tamed yellow, halation"""
    l = (0.2126*x[..., 0]+0.7152*x[..., 1]+0.0722*x[..., 2])[..., None]
    yel = np.clip(np.minimum(x[..., 0], x[..., 1])-x[..., 2]-0.12, 0, 1)[..., None]
    x = l+(x-l)*(1.12-1.1*yel)                                       # sat up, but calm the yellow shirt
    x = np.clip(x*0.95, 0, 1); s = x*x*(3-2*x); x = x*0.5+s*0.5     # contrast
    l = (0.2126*x[..., 0]+0.7152*x[..., 1]+0.0722*x[..., 2])[..., None]
    x = x+(1-l)**2.5*np.array([-0.035, 0.012, 0.05], np.float32)+l**2*np.array([0.045, 0.012, -0.045], np.float32)
    r = np.clip(x[..., 0]-np.maximum(x[..., 1], x[..., 2])-0.08, 0, 1); x[..., 0] += r*0.3; x[..., 1] -= r*0.06
    x = np.where(x > 0.8, 0.8+(x-0.8)*0.5, x)
    x = 0.028+x*0.965                                                  # matte toe
    bl = cv2.GaussianBlur(x, (0, 0), 1.2); x = x+(x-bl)*0.45
    hi = cv2.GaussianBlur(cv2.resize(np.clip(l-0.62, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 6)
    return x+cv2.resize(hi, (W, H))[..., None]*np.array([0.75, 0.32, 0.18], np.float32)   # warm halation on lights

def car_depth(m, bx):
    """pseudo depth (near=1): ground plane perspective + rounded car body from its mask"""
    hor = (bx[1]+0.15*(bx[3]-bx[1])) if bx is not None else H*0.45
    g = np.clip((yy[:, :1]-hor)/(H-hor), 0, 1)**1.1*0.85
    d = np.repeat(g, W, 1)
    if m is not None and bx is not None:
        mb = (m > 0.5).astype(np.uint8)
        dist = cv2.distanceTransform(mb, cv2.DIST_L2, 5); mx = dist.max()+1e-6
        base = float(np.clip((bx[3]-hor)/(H-hor), 0, 1)**1.1*0.85)+0.06
        body = base+0.22*np.sqrt(dist/mx)                              # convex bulge -> volume
        d = d*(1-m)+body*m
    return cv2.GaussianBlur(d, (0, 0), 3)

def shot_image(t, si, s):
    a, b, c, kind, kp, off, mir = SHOTS[si]; u = clamp01((t-a)/(b-a))
    f, idx = frame(c, s); img = grade(f)
    if c == 'A':
        m = mask('A', idx); bx = box('A', idx)
        zf, kz, orb = car_move(kind, u)
        if bx is not None: cx, cy = (bx[0]+bx[2])/2, (bx[1]+bx[3])/2
        else: cx, cy = W/2, H*0.6
        cx = 0.6*cx+0.4*W/2; cy = 0.6*cy+0.4*H/2
        dep = car_depth(m, bx)
        if m is not None:
            # car pop: contact shadow + gentle lift on the body + moving specular sweep
            sh = cv2.GaussianBlur(cv2.dilate((m > 0.5).astype(np.uint8), np.ones((1, 25), np.uint8)).astype(np.float32), (0, 0), 14)
            img = img*(1-0.35*np.clip(sh-m, 0, 1)[..., None])
            img = img*(1+0.08*m[..., None])
            if bx is not None:
                bw = max(bx[2]-bx[0], 1); pos = bx[0]-0.3*bw+1.6*bw*u
                band = np.exp(-(((xx-pos)+(yy-bx[1])*0.55)/(0.09*bw))**2)
                spec = band*m*np.clip(0.4+(img.mean(2)), 0, 1)
                img = img+spec[..., None]*np.array([1.0, 0.97, 0.92], np.float32)*0.32
        # 2.5D: sample src at c + (p-c)/(zf*(1+kz*d)) - orbit*d
        dz = warpM(dep, M_of(zf, 0, 0, 0, cx, cy))
        sc = zf*(1+kz*dz)
        mapx = (cx+(xx-cx)/sc-orb*(dz-0.4)).astype(np.float32)
        mapy = (cy+(yy-cy)/sc-orb*0.25*(dz-0.4)).astype(np.float32)
        return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # dancer
    if kind == 'jump':
        m = mask('B', idx)
        if m is not None and u > 0.08:
            for lag, al in ((18, 0.22), (10, 0.34)):
                fp, ip = frame('B', s-lag/FPS); mp = mask('B', ip)
                if mp is not None:
                    a3 = (mp*(1-m))[..., None]*al
                    img = img*(1-a3)+np.clip(grade(fp)*1.25, 0, 1)*a3
    # reframing on the big beats inside long dance shots: wide <-> tight
    if kind == 'sync' and b-a > 1.0:
        k = sum(1 for p in PO if a+0.05 < p <= t)
        tight = k % 2 == 1
        last = max([p for p in PO if a+0.05 < p <= t], default=a)
        e = ease_out((t-last)/0.12)
        zt = 1.22 if tight else 1.0; zp = 1.0 if tight else 1.22
        zz = zp+(zt-zp)*e if k > 0 else 1.0
        if zz > 1.001:
            dcx = dancer_cx(idx); img = warpM(img, M_of(zz, 0, (W/2-dcx)*(zz-1)*0.8, -H*0.04*(zz-1)/0.22, dcx, H*0.55))
    if mir: img = img[:, ::-1].copy()
    return img

enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                        '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p', OUT], stdin=subprocess.PIPE)
SH = 0.5/FPS
nout = int(END*FPS)
KR = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(nout)
for k in KR:
    t = k/FPS; si = shot_at(t); a, b, c, kind, kp, off, mir = SHOTS[si]
    def zf_at(tt): return car_move(kind, clamp01((tt-a)/(b-a)))[0] if c == 'A' else 1.0
    c0, c1 = camera(t), camera(t+SH)
    speed = abs(c1[0]-c0[0])*900+abs(c1[1]-c0[1])*25+(abs(c1[2]-c0[2])+abs(c1[3]-c0[3]))*0.6+abs(zf_at(t+SH)-zf_at(t))*900
    ns = int(min(max(1, speed), 8))
    acc = 0
    for j in range(ns):
        tt = t+SH*j/max(ns-1, 1); u = clamp01((tt-a)/(b-a))
        img = shot_image(min(tt, b-1e-4), si, float(ramps[si](u)))
        z, ang, dx, dy = camera(tt)
        acc = acc+warpM(img, M_of(cover(z, ang, dx, dy), ang, dx, dy))
    y = acc/ns
    ca = min(speed, 14)/14*0.007+sum(0.012*amp*math.exp(-(t-h)*5) for h, amp in HITS if t >= h)
    if ca > 0.0008:
        R = cv2.warpAffine(y[..., 0], cv2.getRotationMatrix2D((W/2, H/2), 0, 1+ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        B = cv2.warpAffine(y[..., 2], cv2.getRotationMatrix2D((W/2, H/2), 0, 1-ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        y = np.dstack([R, y[..., 1], B])
    fl = sum(0.85*amp*math.exp(-(t-h)*14) for h, amp in HITS if t >= h)+sum(0.1*math.exp(-(t-p)*14) for p in PO if t >= p)
    if fl > 0.005:
        sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
        y = y*(1+fl*0.45)+cv2.resize(sm, (W, H))*fl*0.75
    if t > END-0.04: y = y*0
    gr = cv2.resize(rng.normal(0, 0.022, (H//2, W//2)).astype(np.float32), (W, H))[..., None]
    y = y*VIG+gr
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 120 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
