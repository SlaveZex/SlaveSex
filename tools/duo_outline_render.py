"""v7: premium fast edit with animated RGB outlines (main character / people / cars),
main-character-aware snap reframing, ultra-fast motion-blurred transitions."""
import subprocess, sys, math, json, pickle, glob, os, numpy as np, cv2

SRC, OUT, TRACK, CFG = sys.argv[1:5]
cfg = json.load(open(CFG))
MAIN_IDS = set(cfg['main_ids'])
W, H, SFPS, OFPS = 720, 1280, 60, 60
BEATS = [0.07,0.46,0.93,1.39,1.86,2.3,2.76,3.23,3.69,4.16,4.6,5.06,5.53,5.99,6.46,6.9,7.36,
         7.83,8.29,8.75,9.22,9.68,10.15,10.59,11.05,11.52,11.98,12.45,12.91,13.37,13.84,14.3,14.76]
CUTS = [3.967, 7.633, 11.167]
DUR, TAIL = 15.1667, 0.3
TOTAL = DUR + TAIL
SCENE_GAIN = [1.22, 1.0, 0.93, 0.74]
SPOT = [(0.93, 1.86), (5.53, 6.46), (12.91, 13.84)]
SPIN360 = 9.22            # in-scene 360 spin (centered on this beat)
ZOOMTHRU = 13.84          # in-scene zoom-through
FX = [(1.86,'whipx',1),(2.76,'zoomout',0),(3.23,'whipy',-1),(4.6,'roll',1),(5.06,'zoomin',0),
      (6.46,'whipx',-1),(6.9,'whipy',1),(8.29,'zoomin',0),(8.75,'whipx',1),(10.59,'roll',-1),
      (11.52,'zoomout',0),(12.45,'whipy',-1),(14.3,'spin',1)]
FX_T = [f[0] for f in FX]

raw = subprocess.run(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'], stdout=subprocess.PIPE).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); N = len(F)
TR = pickle.load(open(TRACK, 'rb'))
TKEYS = np.array(sorted(TR))

def gfilter(I, p, r=8, eps=2e-3):
    bf = lambda x: cv2.boxFilter(x, -1, (2*r+1, 2*r+1))
    mI, mp = bf(I), bf(p); a = (bf(I*p) - mI*mp)/(bf(I*I) - mI*mI + eps); b = mp - a*mI
    return np.clip(bf(a)*I + bf(b), 0, 1)
def raw_layers(k):
    main = np.zeros((H, W), np.float32); ppl = main.copy(); car = main.copy(); inst = {}
    for it in TR.get(k, []):
        m = cv2.GaussianBlur(it['mask'].astype(np.float32)/255, (0, 0), 1.3)
        if it['cls'] == 0:
            inst[it['id']] = m
            if it['id'] in MAIN_IDS: main = np.maximum(main, m)
            else: ppl = np.maximum(ppl, m)
        elif it['conf'] > 0.6:
            b = it['box']; ba = max((b[2]-b[0])*(b[3]-b[1]), 1)
            fill = (it['mask'] > 127).sum()/ba
            if 0.45 < fill < 0.95 and (b[2]-b[0]) > 120: car = np.maximum(car, m)
    return main, ppl, car, inst
_LC = {}
def layers_at(s, guide=None):
    """refined masks for main character, other people, cars + per-instance masks at source time s"""
    fi = int(round(s*SFPS)); k = int(TKEYS[np.argmin(np.abs(TKEYS - fi))])
    if k in _LC: return _LC[k]
    acc = None
    for dk, w in ((0, 1.0),):                                  # precise: no temporal blending
        kk = k + dk if (k + dk) in TR else k
        L = raw_layers(kk)
        if acc is None: acc = [L[0]*w, L[1]*w, L[2]*w, {i: m*w for i, m in L[3].items()}]
        else:
            acc[0] += L[0]*w; acc[1] += L[1]*w; acc[2] += L[2]*w
            for i, m in L[3].items(): acc[3][i] = acc[3].get(i, 0) + m*w
    I = cv2.cvtColor(sf(k/SFPS), cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    def up(m): return m
    res = (up(acc[0]), up(acc[1]), up(acc[2]), {i: up(m) for i, m in acc[3].items()})
    if len(_LC) > 6: _LC.clear()
    _LC[k] = res
    return res

# main character centre track (smoothed) for reframing
centers = {}
for k in TKEYS:
    for it in TR[k]:
        if it['cls'] == 0 and it['id'] in MAIN_IDS:
            b = it['box']; centers[k/SFPS] = ((b[0]+b[2])/2, b[1] + (b[3]-b[1])*0.42)
CT = np.array(sorted(centers))
def main_center(s):
    if len(CT) == 0: return (W/2, H/2)
    near = CT[np.abs(CT - s) < 0.25]
    if len(near) == 0: return (W/2, H/2)
    wts = np.exp(-((near - s)/0.12)**2)
    cx = sum(centers[x][0]*w for x, w in zip(near, wts))/wts.sum()
    cy = sum(centers[x][1]*w for x, w in zip(near, wts))/wts.sum()
    return cx, cy

bounds = [0.0] + BEATS[::2]
bounds = sorted(set(round(b, 3) for b in [b for b in bounds if all(abs(b-c) > 0.15 for c in CUTS)] + CUTS + [DUR]))
def remap(t):
    if t >= DUR: return DUR - 1/SFPS
    for a, b in zip(bounds, bounds[1:]):
        if a <= t < b:
            L = b-a; A = (0.38 if L > 0.45 else (0.25 if L > 0.25 else 0.0)) if a < 13.8 else 0.0; u = (t-a)/L
            return a + L*(u - A*math.sin(2*math.pi*u)/(2*math.pi))
    return t
def sf(s): return F[min(max(int(round(s*SFPS)), 0), N-1)]

def clamp01(x): return min(max(x, 0.0), 1.0)
def ease_io(x): x = clamp01(x); return x*x*(3-2*x)
def ease_in(x): x = clamp01(x); return x**3
def ease_out(x): x = clamp01(x); return 1-(1-x)**3
def ease_snap(x): x = clamp01(x); return 1-(1-x)**5          # ultra-fast attack, silky landing
def punch(dt, rise=45, fall=6.5): return (1-math.exp(-dt*rise))*math.exp(-dt*fall) if dt >= 0 else 0.0
def spring(dt, f=3.2, k=6.0): return math.exp(-dt*k)*math.sin(2*math.pi*f*dt) if dt >= 0 else 0.0
def beat_idx(t): return max([i for i, b in enumerate(BEATS) if b <= t+1e-6], default=-1)
def scene_of(t): return sum(1 for c in CUTS if c <= t)

# framing per beat-in-bar: (zoom, follow-main weight, tilt)
FRAMES = [(1.0, 0.0, 0.0), (1.25, 1.0, 0.0), (1.0, 0.0, 0.0), (1.12, 0.6, -1.5)]
SNAP = 0.075
def framing(t):
    """eased snap between framings on each beat, centred on the main character"""
    i = beat_idx(t)
    if i < 0 or t >= DUR: return 1.0, 0.0, 0.0
    cur = FRAMES[i % 4]; prv = FRAMES[(i-1) % 4] if i > 0 else FRAMES[0]
    # no tight framing right around scene cuts / special moves
    def ok(tt): return all(abs(tt-c) > 0.35 for c in CUTS + FX_T) and abs(tt-SPIN360) > 0.3 and abs(tt-ZOOMTHRU) > 0.3
    if not ok(BEATS[i]): cur = FRAMES[0]
    if i > 0 and not ok(BEATS[i-1]): prv = FRAMES[0]
    u = ease_snap((t-BEATS[i])/SNAP)
    return tuple(p + (c-p)*u for p, c in zip(prv, cur))

def camera(t):
    if t >= DUR: return 1.0, 0.0, 0.0, 0.0
    z, ang, dx, dy = 1.0, 0.0, 0.0, 0.0
    for a, b in zip([0.0]+CUTS, CUTS+[DUR]):
        if a <= t < b: z += 0.05*ease_io((t-a)/(b-a))
    if t < 0.5: z += 0.3*(1-ease_snap(t/0.5)); ang += -5*(1-ease_snap(t/0.5))
    fz, fw, ft = framing(t)
    z *= fz; ang += ft
    if fw > 0:
        cx, cy = main_center(remap(t))
        dx += -fw*z*(cx - W/2); dy += -fw*z*(cy - H/2)
    for i, b in enumerate(BEATS):
        dt = t-(b-1/60)
        if 0 <= dt < 1.2:
            strong = (i % 4 == 0) or i == len(BEATS)-1; sgn = 1 if (i//2) % 2 else -1
            z += (0.07 if strong else 0.02)*punch(dt)
            ang += (1.5 if strong else 0.45)*sgn*spring(dt, 3.0, 5.5)
            dx += (12 if strong else 4)*sgn*spring(dt, 2.6, 5.0)
            dy += (7 if strong else 0)*spring(dt+0.04, 3.4, 6.0)
    # ultra-fast scene transitions
    c = CUTS[0]
    if c-0.1 <= t < c: z *= 1 + 1.1*ease_in((t-(c-0.1))/0.1)
    if c <= t < c+0.16: z *= 1 + 1.1*(1-ease_snap((t-c)/0.16))
    c = CUTS[1]
    if c-0.09 <= t < c: u = ease_in((t-(c-0.09))/0.09); dx -= 0.35*W*u; z *= 1+0.75*u
    if c <= t < c+0.14: u = 1-ease_snap((t-c)/0.14); dx += 0.35*W*u; z *= 1+0.75*u
    c = CUTS[2]
    if c-0.1 <= t < c: ang += 60*ease_in((t-(c-0.1))/0.1)
    if c <= t < c+0.16: ang -= 60*(1-ease_snap((t-c)/0.16))
    # in-scene 360 spin: accelerate in before the beat, land on it
    if SPIN360-0.22 <= t < SPIN360+0.12:
        if t < SPIN360: ang += 360*ease_in((t-(SPIN360-0.22))/0.22)*0.75
        else: ang += 270 + 90*ease_snap((t-SPIN360)/0.12)
        z *= 1.05
    for c, kind, d in FX:
        pre, post = 0.09, 0.13
        if not (c-pre <= t < c+post): continue
        q = ease_in((t-(c-pre))/pre) if t < c else 1-ease_snap((t-c)/post)
        if kind == 'whipx': dx += (-d if t < c else d)*0.33*W*q; z *= 1 + 0.72*q
        elif kind == 'whipy': dy += (-d if t < c else d)*0.25*H*q; z *= 1 + 0.6*q
        elif kind == 'zoomin': z *= 1 + 0.85*q
        elif kind == 'zoomout':
            if t >= c: z *= 1 + 0.75*q
            else: z *= 1 + 0.12*q
        elif kind == 'roll': ang += (d if t < c else -d)*50*q; z *= 1 + 0.15*q
        elif kind == 'spin':
            if t < c: ang += d*270*ease_in((t-(c-pre-0.06))/(pre+0.06))
            else: ang += d*(270 + 90*ease_snap((t-c)/post))
    if ZOOMTHRU-0.1 <= t < ZOOMTHRU: z *= 1 + 0.8*ease_in((t-(ZOOMTHRU-0.1))/0.1)
    if ZOOMTHRU <= t < ZOOMTHRU+0.14: z *= 1 + 0.8*(1-ease_snap((t-ZOOMTHRU)/0.14))
    return z, ang, dx, dy

def fit(z, ang, dx, dy):
    a = math.radians(abs(ang) % 180); a = min(a, math.pi - a)
    need = (math.cos(a) + (H/W)*math.sin(a))*1.01
    z = max(z, need)
    lim_x = (z/need - 1)*W/2*need; lim_y = (z/need - 1)*H/2*need
    return z, ang, max(-lim_x, min(lim_x, dx)), max(-lim_y, min(lim_y, dy))

def warp(img, z, ang, dx, dy):
    M = cv2.getRotationMatrix2D((W/2, H/2), ang, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)
VIG = np.clip(1.08 - 0.34*rr**2.0, 0.55, 1)[..., None].astype(np.float32)

def grade(x):
    l = (0.2126*x[...,0]+0.7152*x[...,1]+0.0722*x[...,2])[..., None]
    x = l + (x-l)*1.1
    x = np.clip((x*0.84 - 0.025)/0.975, 0, 1)**1.12
    s = x*x*(3-2*x); x = x*0.7 + s*0.3
    x = x + (1-l)**3*np.array([-0.01, 0.004, 0.022], np.float32) + l**2*np.array([0.02, 0.008, -0.015], np.float32)
    x = np.where(x > 0.8, 0.8 + (x-0.8)*0.6, x)
    bl = cv2.GaussianBlur(x, (0, 0), 1.2); x = x + (x-bl)*0.6
    sm = cv2.GaussianBlur(cv2.resize(np.clip(x-0.6, 0, 1), (W//4, H//4), interpolation=cv2.INTER_AREA), (0, 0), 8)
    return x + 0.26*cv2.resize(sm, (W, H))

C1 = np.array([1.0, 0.0, 0.314], np.float32)     # #ff0050
C2 = np.array([0.0, 0.96, 0.83], np.float32)     # #00f5d4
def duo_field(t):
    g = 0.5 + 0.5*np.sin((yy*0.0045 + xx*0.0018) - t*3.0)
    g = np.clip((g - 0.5)*1.8 + 0.5, 0, 1)[..., None]
    return C1*(1-g) + C2*g
def rgb_field(t, speed, scale):
    """animated rainbow: hue flows diagonally across the frame"""
    hue = ((xx*0.55 + yy*0.85)/scale + t*speed) % 1.0
    hsv = np.dstack([hue*179, np.full_like(hue, 255), np.full_like(hue, 255)]).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)/255

KER = {r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1)) for r in (1, 2, 3, 4, 6)}
def outline(m, width, inner_gap=0):
    mb = (m > 0.5).astype(np.uint8)
    if mb.sum() < 50: return None
    mb = cv2.morphologyEx(mb, cv2.MORPH_OPEN, KER[2])
    n, lab, st, _ = cv2.connectedComponentsWithStats(mb)
    keep = np.zeros_like(mb)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 2500: keep[lab == i] = 1
    mb = keep
    if mb.sum() < 50: return None
    o = cv2.dilate(mb, KER[width]) - (cv2.dilate(mb, KER[inner_gap]) if inner_gap else mb)
    return cv2.GaussianBlur(o.astype(np.float32), (0, 0), 0.55)

EMERGE = cfg.get('emerge', [])     # [start, end, main_id, [girl ids]]
def box_of(k, iid):
    for it in TR.get(k, []):
        if it['id'] == iid: return it['box']
    return None
def emerge(img, t, s):
    for a, b, mid, girls in EMERGE:
        if not (a <= t < b): continue
        u = ease_snap((t-a)/0.28)*(1-ease_in((t-(b-0.22))/0.22))
        if u < 0.01: return img
        k = int(TKEYS[np.argmin(np.abs(TKEYS - int(round(s*SFPS))))])
        _, _, _, inst = layers_at(s)
        mb = box_of(k, mid)
        if mb is None or mid not in inst: return img
        mcx = (mb[0]+mb[2])/2
        out = img.copy(); occl = inst[mid].copy()
        for gid in girls:
            gb = box_of(k, gid)
            if gb is None or gid not in inst: continue
            occl = np.maximum(occl, inst[gid])
            gcx = (gb[0]+gb[2])/2
            for lag, alpha in ((0.12, 0.35), (0.0, 1.0)):          # small trail + clone
                uu = max(u - lag, 0)
                off = (mcx - gcx)*(1 - 0.42*uu)
                sc = 0.94; fy = gb[3]
                M = np.float32([[sc, 0, off + (1-sc)*gcx], [0, sc, (1-sc)*fy - 14*uu]])
                gm = cv2.warpAffine(inst[gid], M, (W, H))[..., None]*alpha
                gi = cv2.warpAffine(img, M, (W, H))*0.8
                out = out*(1-gm) + gi*gm
                if lag == 0:
                    o = outline(gm[..., 0], 1)
                    if o is not None: out = out*(1-o[..., None]*0.8) + C2*o[..., None]*0.8*u
        o3 = cv2.dilate(np.clip(occl*1.6, 0, 1), KER[2])
        o3 = cv2.GaussianBlur(o3, (0, 0), 1.2)[..., None]              # real people stay in front
        return out*(1-o3) + img*o3
    return img


# ======================= v12 extras: emojis, sticker, clones =======================
from PIL import Image as _PI
EMO = {}
for _n in ('fire', 'cool', 'money', 'heart', 'crown'):
    _a = np.asarray(_PI.open(f'emo/{_n}.png').convert('RGBA')).astype(np.float32)/255
    EMO[_n] = _a
def box_near(s, iid):
    k = int(TKEYS[np.argmin(np.abs(TKEYS - int(round(s*SFPS))))])
    return box_of(k, iid)
def ease_back(x, o=2.2):
    x = clamp01(x); return 1 + (o+1)*(x-1)**3 + o*(x-1)**2
def paste_rgba(img, rgba, cx, cy, size, ang=0.0, alpha=1.0, shadow=True):
    h0, w0 = rgba.shape[:2]; sc = size/max(h0, w0)
    if sc <= 0.02 or alpha <= 0.01: return img
    M = cv2.getRotationMatrix2D((w0/2, h0/2), ang, sc)
    M[0, 2] += cx - w0/2; M[1, 2] += cy - h0/2
    lay = cv2.warpAffine(rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    a = lay[..., 3:4]*alpha
    if shadow:
        sh = cv2.GaussianBlur(np.roll(np.roll(a[..., 0], int(size*0.06), 0), int(size*0.04), 1), (0, 0), size*0.06)[..., None]
        img = img*(1 - sh*0.45)
    return img*(1-a) + lay[..., :3]*a
# (start, end, emoji, anchor id or None, anchor mode, size, dx, dy)
EMOJI_EV = [
    (0.98, 1.84, 'fire', 2, 'head', 115, 0, -70),
    (5.58, 6.44, 'fire', 2, 'head', 115, 0, -70),
    (12.95, 13.82, 'crown', 155, 'crown', 110, 0, 0),
    (10.15, 10.58, 'cool', 155, 'face', 0, 0, 0),
    (9.85, 10.5, 'heart', 154, 'side', 70, -60, 0),
    (9.95, 10.5, 'heart', 123, 'side', 70, 60, 0),
    (12.05, 12.85, 'heart', 174, 'side', 70, -60, 0),
    (12.15, 12.85, 'heart', 123, 'side', 70, 60, 0),
]
MONEY = (4.16, 5.05)       # money burst from the car (scene 2)
_rng_m = np.random.default_rng(11)
MONEY_P = [dict(vx=_rng_m.uniform(-520, 520), vy=_rng_m.uniform(-1150, -700), rot=_rng_m.uniform(-400, 400),
                sz=_rng_m.uniform(60, 95), dl=_rng_m.uniform(0, 0.12)) for _ in range(9)]
def emojis(img, t, s):
    for a, b, nm, iid, mode, size, ox, oy in EMOJI_EV:
        if not (a <= t < b): continue
        bx = box_near(s, iid)
        if bx is None: continue
        bw, bh = bx[2]-bx[0], bx[3]-bx[1]; cx = (bx[0]+bx[2])/2
        if mode == 'head': cy = bx[1] + oy; cx += ox
        elif mode == 'crown': cy = bx[1] + 10; size = bw*0.5
        elif mode == 'face': cy = bx[1] + bh*0.085; size = bw*0.36
        else: cy = bx[1] + bh*0.08 + 18*math.sin((t-a)*7); cx += ox + (bw/2)*np.sign(ox)
        u_in = ease_back((t-a)/0.2); u_out = 1 - ease_in((t-(b-0.12))/0.12)
        sc = max(u_in*u_out, 0)
        bob = 8*math.sin((t-a)*2*math.pi*2.15)
        ang = 10*math.sin((t-a)*9)*math.exp(-(t-a)*3) + (6*math.sin((t-a)*5) if nm == 'fire' else 0)
        if mode == 'face': bob = 0; ang = 0
        img = paste_rgba(img, EMO[nm], cx, cy + bob, size*sc, ang, 1.0)
    a, b = MONEY
    if a <= t < b:
        bx = None
        k = int(TKEYS[np.argmin(np.abs(TKEYS - int(round(s*SFPS))))])
        for it in TR.get(k, []):
            if it['cls'] != 0 and it['conf'] > 0.5: bx = it['box']
        ox, oy = ((bx[0]+bx[2])/2, bx[1] + (bx[3]-bx[1])*0.3) if bx else (W*0.5, H*0.78)
        for p in MONEY_P:
            tt = t - a - p['dl']
            if tt < 0: continue
            x = ox + p['vx']*tt; y = oy + p['vy']*tt + 0.5*2600*tt*tt
            fade = 1 - ease_in((t-(b-0.2))/0.2)
            img = paste_rgba(img, EMO['money'], x, y, p['sz']*ease_back(tt/0.15), p['rot']*tt, fade)
    return img

STICKER = (2.84, 3.62, 2)        # main character turns into a die-cut sticker
def sticker(img, t, s):
    a, b, iid = STICKER
    if not (a <= t < b): return img
    _, _, _, inst = layers_at(s)
    if iid not in inst: return img
    u = ease_back((t-a)/0.22, 1.6)*(1-ease_in((t-(b-0.16))/0.16))
    m = (inst[iid] > 0.5).astype(np.uint8)
    bx = box_near(s, iid)
    if bx is None or m.sum() < 500: return img
    cx, cy = (bx[0]+bx[2])/2, (bx[1]+bx[3])/2
    border = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))).astype(np.float32)
    border = cv2.GaussianBlur(border, (0, 0), 1.0)
    rgba_col = np.where(m[..., None] > 0, img, 1.0)               # subject + white die-cut border
    M = cv2.getRotationMatrix2D((cx, cy), -7*u, 1 + 0.13*u); M[1, 2] -= 30*u
    lay = cv2.warpAffine(rgba_col, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    al = cv2.warpAffine(border, M, (W, H))[..., None]*min(1, u*1.4)
    sh = cv2.GaussianBlur(np.roll(np.roll(al[..., 0], 22, 0), 14, 1), (0, 0), 12)[..., None]
    base = img*(1 - 0.25*min(1, u))
    base = base*(1 - sh*0.6)
    return base*(1-al) + lay*al

CLONES = (13.0, 13.82, 155, [174, 123])     # main character clones step out from behind everyone
def clones(img, t, s):
    a, b, mid, others = CLONES
    if not (a <= t < b): return img
    u = ease_snap((t-a)/0.25)*(1-ease_in((t-(b-0.18))/0.18))
    if u < 0.01: return img
    _, _, _, inst = layers_at(s)
    mb = box_near(s, mid)
    if mb is None or mid not in inst: return img
    mcx = (mb[0]+mb[2])/2
    out = img.copy()
    occl = inst[mid].copy()
    for o in others:
        if o in inst: occl = np.maximum(occl, inst[o])
    for sgn in (-1, 1):
        off = sgn*175*u; sc = 0.9; fy = mb[3]
        M = np.float32([[sc, 0, off + (1-sc)*mcx], [0, sc, (1-sc)*fy - 18*u]])
        gm = cv2.warpAffine(inst[mid], M, (W, H))[..., None]*min(1, u*1.3)
        out = out*(1-gm) + cv2.warpAffine(img, M, (W, H))*0.72*gm
        o = outline(gm[..., 0], 1)
        if o is not None: out = out*(1-o[..., None]*0.7*u) + C1*o[..., None]*0.7*u
    o3 = cv2.GaussianBlur(cv2.dilate(np.clip(occl*1.6, 0, 1), KER[2]), (0, 0), 1.2)[..., None]
    return out*(1-o3) + img*o3

for _n in ('sparkle', 'bolt', 'hundred', 'star'):
    EMO[_n] = np.asarray(_PI.open(f'emo/{_n}.png').convert('RGBA')).astype(np.float32)/255
def _head_raw(k, iid):
    for it in TR.get(k, []):
        if it['id'] != iid: continue
        m = it['mask']; x0, y0, x1, y1 = [int(v) for v in it['box']]; bh = y1-y0
        band = m[y0+int(bh*0.15):y0+int(bh*0.35), x0:x1]
        ys, xs = np.nonzero(band > 127)
        if len(xs) == 0: return None
        cx = int(np.median(xs))+x0; hw = max(int((x1-x0)*0.16), 8)
        col = m[:, max(cx-hw, 0):cx+hw]
        rows = np.nonzero((col > 127).sum(1) > hw*0.5)[0]; rows = rows[rows >= y0-5]
        if len(rows) == 0: return None
        top = rows.min()
        xs2 = np.nonzero(m[min(top+int(bh*0.06), H-1), :] > 127)[0]
        xs2 = xs2[(xs2 > cx-hw*2) & (xs2 < cx+hw*2)]
        hc = xs2.mean() if len(xs2) else cx
        hwid = (xs2.max()-xs2.min()) if len(xs2) > 2 else hw*2
        return hc, top, hwid
    return None
def head_at(s, iid):
    """temporally smoothed head top (x, y, width)"""
    k = int(TKEYS[np.argmin(np.abs(TKEYS - int(round(s*SFPS))))])
    pts = []
    for dk in (-4, -2, 0, 2, 4):
        r = _head_raw(k+dk, iid)
        if r: pts.append((r, math.exp(-(dk/3)**2)))
    if not pts: return None
    w = sum(p[1] for p in pts)
    return tuple(sum(p[0][j]*p[1] for p in pts)/w for j in range(3))

def paste2(img, rgba, cx, cy, sx, sy, ang=0.0, alpha=1.0, glow=None):
    h0, w0 = rgba.shape[:2]
    if sx < 1 or sy < 1 or alpha <= 0.01: return img
    a = math.radians(ang); c, s_ = math.cos(a), math.sin(a)
    kx, ky = sx/w0, sy/h0
    M = np.float32([[c*kx, -s_*ky, 0], [s_*kx, c*ky, 0]])
    M[0, 2] = cx - (M[0, 0]*w0/2 + M[0, 1]*h0/2); M[1, 2] = cy - (M[1, 0]*w0/2 + M[1, 1]*h0/2)
    lay = cv2.warpAffine(rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    al = lay[..., 3:4]*alpha
    sz = max(sx, sy)
    sh = cv2.GaussianBlur(np.roll(np.roll(al[..., 0], int(sz*0.06), 0), int(sz*0.04), 1), (0, 0), sz*0.06)[..., None]
    img = img*(1 - sh*0.4)
    if glow is not None:
        g = cv2.GaussianBlur(al[..., 0], (0, 0), sz*0.22)[..., None]
        img = img + g*np.array(glow, np.float32)*0.9
    return img*(1-al) + lay[..., :3]*al

def bounce(x):
    x = clamp01(x); n, d = 7.5625, 2.75
    if x < 1/d: return n*x*x
    if x < 2/d: x -= 1.5/d; return n*x*x + 0.75
    if x < 2.5/d: x -= 2.25/d; return n*x*x + 0.9375
    x -= 2.625/d; return n*x*x + 0.984375

GOLD, ORANGE, PINK, CYAN, YEL = (1, .8, .2), (1, .45, .1), (1, .2, .55), (.2, .9, .9), (1, .95, .3)
# t0, t1, emoji, id, mode, size-factor, ox, oy, enter, glow, sparkles
EV2 = [
    (0.98, 1.84, 'fire', 2, 'head', 1.3, 0, -0.55, 'pop', ORANGE, False),
    (2.30, 2.72, 'bolt', 2, 'side', 0.9, -1, 0.25, 'zoom', YEL, False),
    (2.36, 2.72, 'bolt', 2, 'side', 0.9, 1, 0.25, 'zoom', YEL, False),
    (5.58, 6.44, 'fire', 2, 'head', 1.3, 0, -0.55, 'spin', ORANGE, True),
    (7.83, 8.24, 'hundred', 155, 'side', 1.0, 1, 0.1, 'pop', PINK, False),
    (9.85, 10.5, 'heart', 154, 'float', 0.8, -1, 0, 'pop', PINK, False),
    (9.95, 10.5, 'heart', 123, 'float', 0.8, 1, 0, 'pop', PINK, False),
    (10.15, 10.58, 'cool', 155, 'face', 1.18, 0, 0, 'drop', None, False),
    (12.05, 12.85, 'heart', 174, 'float', 0.8, -1, 0, 'pop', PINK, False),
    (12.15, 12.85, 'heart', 123, 'float', 0.8, 1, 0, 'pop', PINK, False),
    (12.95, 13.82, 'crown', 155, 'crown', 1.25, 0, 0, 'drop', GOLD, True),
    (14.76, 15.12, 'star', 155, 'burst', 0.7, 0, 0, 'zoom', GOLD, False),
]
def last_beat_dt(t):
    i = beat_idx(t); return t - BEATS[i] if i >= 0 else 9
def emojis2(img, t, s):
    s = min(s, DUR - 2/SFPS)
    for (a, b, nm, iid, mode, fac, ox, oy, enter, glow, spark) in EV2:
        if not (a <= t < b + 0.4): continue
        hd = head_at(s, iid)
        if hd is None: continue
        hx, hy, hw = hd; hw = max(hw, 40)
        size = hw*fac
        if mode == 'head': cx, cy = hx, hy + oy*hw*1.4 - size*0.1
        elif mode == 'crown': cx, cy = hx, hy - size*0.28
        elif mode == 'face': cx, cy = hx, hy + hw*0.62
        elif mode == 'side': cx, cy = hx + ox*hw*1.35, hy + oy*hw*2
        elif mode == 'float': cx, cy = hx + ox*hw*1.25 + 14*math.sin((t-a)*6), hy - 30 - 70*(t-a)
        else: cx, cy = hx, hy + hw*1.2
        u = (t - a)/0.24
        alive = t < b
        if mode == 'burst':                       # radial star burst
            for j in range(10):
                ang0 = j*36 + 15; r = 40 + 520*ease_out((t-a)/0.35)
                fa = 1 - ease_in((t-a-0.15)/0.25)
                img = paste2(img, EMO['star'], cx + r*math.cos(math.radians(ang0)), cy + r*math.sin(math.radians(ang0)),
                             size*0.6*fa, size*0.6*fa, (t-a)*500, fa, glow)
            continue
        if alive:
            sc, ang, dy, al = 1.0, 0.0, 0.0, 1.0
            if enter == 'pop': sc = ease_back(u, 2.6)
            elif enter == 'spin': sc = ease_out(u); ang = 540*(1-ease_out(u))
            elif enter == 'zoom': sc = 1 + 2.2*(1-ease_snap(u)); al = clamp01(u*2)
            elif enter == 'drop': dy = -(hy + 200)*(1-bounce((t-a)/0.42)); sc = 1
            # squash & stretch on entry + beat pulse
            sq = 0.22*math.exp(-(t-a)*9)*math.sin((t-a)*34)
            bp = punch(last_beat_dt(t), 60, 9)
            sx = size*sc*(1 + sq + 0.16*bp); sy = size*sc*(1 - sq + 0.1*bp)
            if nm == 'fire': sy *= 1 + 0.08*math.sin(t*31); sx *= 1 + 0.05*math.sin(t*23)
            out = 1 - ease_in((t-(b-0.12))/0.12)
            if mode not in ('face', 'crown'): ang += 9*math.sin((t-a)*7)
            if mode == 'crown': ang += 4*math.sin((t-a)*5)
            img = paste2(img, EMO[nm], cx, cy + dy, sx*out, sy*out, ang, al, glow)
            if spark:
                for j in range(4):
                    ph = (t-a)*2.2 + j*0.25
                    tw = max(0.0, math.sin(ph*2*math.pi))
                    rr = size*0.85
                    px = cx + rr*math.cos(j*1.7 + (t-a)*2); py = cy + dy + rr*0.7*math.sin(j*1.7 + (t-a)*2)
                    img = paste2(img, EMO['sparkle'], px, py, size*0.32*tw*out, size*0.32*tw*out, 0, 1, None)
        else:                                     # exit burst: mini copies fly out and shrink
            te = t - b
            if te < 0.3 and mode not in ('face',):
                for j in range(6):
                    an = math.radians(j*60 + 20); r = 30 + 260*ease_out(te/0.3)
                    k = (1 - te/0.3)
                    img = paste2(img, EMO['sparkle'] if j % 2 else EMO[nm], cx + r*math.cos(an), cy + r*math.sin(an) + 200*te*te,
                                 size*0.3*k, size*0.3*k, te*400, k, None)
    # money burst (kept)
    a, b = MONEY
    if a <= t < b:
        bx = None
        k = int(TKEYS[np.argmin(np.abs(TKEYS - int(round(s*SFPS))))])
        for it in TR.get(k, []):
            if it['cls'] != 0 and it['conf'] > 0.5: bx = it['box']
        ox_, oy_ = ((bx[0]+bx[2])/2, bx[1] + (bx[3]-bx[1])*0.3) if bx else (W*0.5, H*0.78)
        for p in MONEY_P:
            tt = t - a - p['dl']
            if tt < 0: continue
            x = ox_ + p['vx']*tt; y = oy_ + p['vy']*tt + 0.5*2600*tt*tt
            fade = 1 - ease_in((t-(b-0.2))/0.2)
            sz = p['sz']*ease_back(tt/0.15)
            img = paste2(img, EMO['money'], x, y, sz, sz, p['rot']*tt, fade, (0.3, 1, 0.4))
    return img

from PIL import ImageFont as _IF, ImageDraw as _ID
F_BIG = _IF.truetype('fonts/Anton-Regular.ttf', 300)
F_SM = _IF.truetype('fonts/InstrumentSerif-Italic.ttf', 104)
_GL = {}
def glyph(ch, font, key):
    k = (ch, key)
    if k not in _GL:
        bb = font.getbbox(ch); w = max(bb[2]-bb[0], 1) + 20; h = font.size*1.5
        im = _PI.new('RGBA', (int(w), int(h)), (0, 0, 0, 0))
        _ID.Draw(im).text((10 - bb[0], 0), ch, font=font, fill=(255, 255, 255, 255))
        _GL[k] = (np.asarray(im).astype(np.float32)/255, font.getlength(ch), 10 - bb[0])
    return _GL[k]
TEXTS = [  # start, end, big word, small italic, big centre y (frac of H), small colour
    (0.93, 1.86, 'LATE', 'night energy', 0.40, C2),
    (5.53, 6.46, 'VIBES', 'only', 0.44, C1),
    (12.91, 13.84, 'MAIN', 'character', 0.40, C2),
]
def _place(canvas_rgb, canvas_a, g, x, y, sc, alpha, col):
    a = g[..., 3]
    h0, w0 = a.shape
    M = np.float32([[sc, 0, x], [0, sc, y]])
    al = cv2.warpAffine(a, M, (W, H))*alpha
    canvas_a[:] = np.maximum(canvas_a, al)
    canvas_rgb[:] = canvas_rgb*(1-al[..., None]) + np.array(col, np.float32)*al[..., None]
def text_layer(t, which):
    for a, b, big, small, cyf, scol in TEXTS:
        if not (a <= t < b): continue
        rgb = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32)
        out_p = ease_in((t-(b-0.16))/0.16)
        if which == 'big':
            pulse = 1 + 0.035*punch(last_beat_dt(t), 60, 8)
            track = 6 + 22*ease_out((t-a)/(b-a))
            widths = [glyph(c, F_BIG, 'b')[1] for c in big]
            total = sum(widths) + track*(len(big)-1)
            sc0 = min(1.0, (W*0.92)/total)*pulse
            x = W/2 - total*sc0/2; cy = H*cyf
            for j, c in enumerate(big):
                g, adv, gox = glyph(c, F_BIG, 'b')
                p = ease_snap((t-a-0.03*j)/0.22)
                if p <= 0: x += (adv+track)*sc0; continue
                e = clamp01(out_p*1.4 - 0.08*j)
                sc = sc0*(1 + 0.35*(1-p))
                yy0 = cy - F_BIG.size*0.75*sc + 140*(1-p) - 120*e
                _place(rgb, al, g, x - gox*sc - (sc-sc0)*adv/2, yy0, sc, p*(1-e), (1, 1, 1))
                x += (adv+track)*sc0
            return rgb, al
        else:
            tt = t - a - 0.14
            if tt <= 0: return None
            widths = [glyph(c, F_SM, 's')[1] for c in small]
            total = sum(widths)
            x = W/2 - total/2 + 40; cy = H*cyf + F_BIG.size*0.42
            x0s = x
            for j, c in enumerate(small):
                g, adv, gox = glyph(c, F_SM, 's')
                x = x0s + F_SM.getlength(small[:j])
                p = ease_out((tt - 0.025*j)/0.16)
                if p > 0:
                    _place(rgb, al, g, x - gox, cy - F_SM.size*0.75 + 30*(1-p) - 60*out_p, 1.0, p*(1-out_p), scol)
                x += adv
            return rgb, al
    return None
def text_behind(img, t, s):
    L = text_layer(t, 'big')
    if L is None: return img
    rgb, al = L
    sh = cv2.GaussianBlur(np.roll(np.roll(al, 10, 0), 6, 1), (0, 0), 10)[..., None]
    out = img*(1 - sh*0.55)
    glow = cv2.GaussianBlur(al, (0, 0), 14)[..., None]*np.array([0.5, 0.9, 1.0], np.float32)*0.35
    out = out + glow
    a3 = al[..., None]*0.96
    out = out*(1-a3) + rgb*a3
    mm, pp, _, _ = layers_at(s)
    people = cv2.GaussianBlur(np.clip(np.maximum(mm, pp)*1.3, 0, 1), (0, 0), 1.0)[..., None]
    return out*(1-people) + img*people
def text_front(img, t):
    L = text_layer(t, 'small')
    if L is None: return img
    rgb, al = L
    glow = cv2.GaussianBlur(al, (0, 0), 9)[..., None]
    col = rgb/np.maximum(al[..., None], 1e-3)
    img = img + glow*col*0.9
    a3 = al[..., None]
    return img*(1-a3) + rgb*a3 + a3*0.15

TRAIL_LAGS = [(0.045, 0.42), (0.09, 0.30), (0.135, 0.20), (0.18, 0.12)]
def motion_trail(img, t, s):
    """coloured echo trail of everyone's movement, always behind the live people"""
    if t >= DUR: return img
    mm, pp, _, _ = layers_at(s)
    cur = np.clip(np.maximum(mm, pp), 0, 1)
    out = img.copy()
    boost = 1 + 0.8*max((punch(t-b, 60, 5) for b in BEATS if b <= t), default=0)
    for j, (lag, a) in reversed(list(enumerate(TRAIL_LAGS))):
        tl = t - lag
        if tl < 0: continue
        sl = remap(tl)
        if scene_of(sl) != scene_of(s): continue
        gm_, gp_, _, _ = layers_at(sl)
        gm = np.clip(np.maximum(gm_, gp_), 0, 1)
        moved = np.clip(gm - cur, 0, 1)                      # only where they are NOT now
        if moved.max() < 0.05: continue
        gimg = grade(sf(sl).astype(np.float32)/255*SCENE_GAIN[scene_of(sl)])
        col = C2 if j % 2 == 0 else C1
        ghost = gimg*0.45 + col*0.55
        al = (moved*min(1.0, a*boost))[..., None]
        out = out*(1-al) + ghost*al
        out = out + cv2.GaussianBlur(moved, (0, 0), 6)[..., None]*col*a*0.35
    return out

def draw_outlines(img, t, s, lv_main, lv_ppl, lv_car, spot_d, reveal=1.0):
    mm, pp, cc, _ = layers_at(s)
    out = img
    if spot_d > 0.01:                                           # spotlight: world dims around everyone
        allm = np.clip(mm + pp, 0, 1); allm = cv2.GaussianBlur(allm, (0, 0), 2)[..., None]
        gray = (0.2126*img[...,0]+0.7152*img[...,1]+0.0722*img[...,2])[..., None]
        world = cv2.GaussianBlur(img*0.35 + gray*0.65, (0, 0), 3.5)*0.4
        out = img*(1-spot_d) + (world*(1-allm) + img*allm)*spot_d
    if t < DUR: out = text_behind(out, t, s)
    fld = duo_field(t)
    glow_acc = np.zeros((H, W), np.float32)
    line_acc = np.zeros((H, W), np.float32)
    for m, lv, wd, gl in ((cc, lv_car, 1, 0.5), (pp, lv_ppl, 1, 0.7), (mm, lv_main, 1, 1.0)):
        if lv < 0.02: continue
        o = outline(m, wd)
        if o is None: continue
        line_acc = np.maximum(line_acc, o*lv)
        glow_acc += o*lv*gl
    if line_acc.max() <= 0: return out
    if reveal < 0.999:                                   # line draws itself around the main character
        cx, cy = main_center(s)
        angf = (np.arctan2(yy-cy, xx-cx) + math.pi)/(2*math.pi)
        rv = np.clip((reveal*1.15 - angf)/0.15, 0, 1)
        head = np.exp(-((reveal*1.15 - angf)/0.03)**2)*(reveal < 1)
        line_acc = line_acc*rv + line_acc*head*1.5; glow_acc = glow_acc*rv + glow_acc*head*2.5
    g1 = cv2.GaussianBlur(glow_acc, (0, 0), 3); g2 = cv2.GaussianBlur(glow_acc, (0, 0), 10)
    glow = (g1*0.9 + g2*0.9)[..., None]*fld
    # chromatic offset on the line itself for that RGB-split look
    la = line_acc[..., None]
    shifted = np.dstack([np.roll(line_acc, 2, 1), line_acc, np.roll(line_acc, -2, 1)])
    out = out + glow*0.9
    out = out*(1-la) + (fld*0.75 + 0.25)*la
    # main character: second thin white core line for definition
    return out

enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
    '-r',str(OFPS),'-i','-','-c:v','libx264','-preset','slow','-crf','15','-pix_fmt','yuv420p',OUT], stdin=subprocess.PIPE)
SHUTTER = 0.5/OFPS
nout = int(round(TOTAL*OFPS))
for k in range(nout):
    t = k/OFPS
    c0 = camera(t); c1 = camera(t+SHUTTER)
    speed = abs(c1[0]-c0[0])*900 + abs(c1[1]-c0[1])*25 + (abs(c1[2]-c0[2]) + abs(c1[3]-c0[3]))*0.6
    ns = int(min(max(2, speed), 22))
    if t < DUR:
        s0 = remap(t); s1 = remap(min(t+SHUTTER, DUR-1e-3))
        nsrc = int(min(max((s1-s0)*SFPS*2, 1), 6))
        img = sum(sf(s0+(s1-s0)*j/nsrc).astype(np.float32) for j in range(nsrc))/(255.0*nsrc)
    else:
        s0 = s1 = DUR - 2/SFPS; img = sf(s0).astype(np.float32)/255
    img = img*SCENE_GAIN[scene_of(min(t, DUR-0.01))]
    img = grade(img)
    # outline levels: main always on, others pulse on beats, everything full in spotlight windows
    i = beat_idx(t)
    eb = punch(t-BEATS[i], 60, 5) if i >= 0 else 0
    db = max((punch(t-b, 60, 3.5) for b in BEATS[::4] if b <= t), default=0)
    spot_d = 0.0
    for a, b in SPOT:
        if a <= t < b+0.15: spot_d = max(spot_d, ease_out((t-a)/0.08)*(1-ease_in((t-b)/0.15)))
    outro = clamp01((t-DUR)/0.25) if t >= DUR else 0
    lv_main = min(1.0, 0.5 + 0.5*eb + spot_d + outro)
    lv_ppl = min(1.0, 0.9*db + spot_d + outro)
    lv_car = min(1.0, 0.9*db + 0.6*spot_d + 0.7*outro)
    if i >= 0 and t < 0.25: lv_main = lv_ppl = lv_car = 0                   # clean open
    reveal = 1.0
    for a, b in [(0.25, 0)] + [(a, 0) for a, _ in SPOT]:
        if a <= t < a + 0.3: reveal = ease_io((t-a)/0.3)
    # RGB time echo on strong beats: colour channels sampled from earlier moments
    if t < DUR:
        echo = max((math.exp(-(t-b)*9) for b in BEATS[::4] if 0 <= t-b < 0.5), default=0)
        if echo > 0.05:
            g1 = grade(sf(remap(max(t-0.05, 0))).astype(np.float32)/255); g2 = grade(sf(remap(max(t-0.1, 0))).astype(np.float32)/255)
            e = echo*0.8
            img = np.dstack([img[...,0], img[...,1]*(1-e) + g1[...,1]*e, img[...,2]*(1-e) + g2[...,2]*e])
    sm_ = (s0 + s1)/2 if t < DUR else s0
    if t < DUR: img = motion_trail(img, t, sm_); img = emerge(img, t, sm_); img = clones(img, t, sm_)
    img = draw_outlines(img, t, sm_, lv_main, lv_ppl, lv_car, spot_d, reveal)
    if t < DUR + 0.3: img = emojis2(img, t, sm_)
    acc = np.zeros_like(img)
    for j in range(ns):
        z, ang, dx, dy = fit(*camera(t + SHUTTER*j/max(ns-1, 1)))
        acc += warp(img, z, ang, dx, dy)
    y = acc/ns
    ca = min(speed, 22)/22*0.009
    if ca > 0.0008:
        R = cv2.warpAffine(y[...,0], cv2.getRotationMatrix2D((W/2, H/2), 0, 1+ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        B = cv2.warpAffine(y[...,2], cv2.getRotationMatrix2D((W/2, H/2), 0, 1-ca), (W, H), borderMode=cv2.BORDER_REFLECT)
        y = np.dstack([R, y[...,1], B])
    bloom = sum(0.3*math.exp(-abs(t-c)*30) for c in CUTS + [SPIN360, ZOOMTHRU] + FX_T) + (0.35*math.exp(-(t-14.76)*14) if t >= 14.76 else 0)
    if bloom > 0.01:
        sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
        y = y*(1+bloom*0.5) + cv2.resize(sm, (W, H))*bloom
    if t >= DUR - 0.04: y = y*0
    # warm light leak sweeping across on transitions
    for c in CUTS + [SPIN360]:
        u = (t - (c-0.12))/0.45
        if 0 <= u < 1:
            cxl = -0.3*W + u*1.6*W
            leak = np.exp(-(((xx-cxl)/(W*0.35))**2 + ((yy-H*0.35)/(H*0.6))**2))*math.sin(math.pi*u)
            y = y + leak[..., None]*np.array([1.0, 0.45, 0.15], np.float32)*0.55
    y = y*VIG
    bar = 0.0
    for a, b in SPOT:
        if a-0.05 <= t < b+0.2: bar = max(bar, ease_out((t-a+0.05)/0.15)*(1-ease_in((t-b)/0.2)))
    if bar > 0.005:
        bh = int(H*0.085*bar)
        y[:bh] = 0; y[H-bh:] = 0
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 120 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
