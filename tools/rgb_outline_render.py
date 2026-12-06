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
DUR, TAIL = 15.1667, 1.5
TOTAL = DUR + TAIL
SPOT = [(0.93, 1.86), (5.53, 6.46), (12.91, 13.84)]
SPIN360 = 9.22            # in-scene 360 spin (centered on this beat)
ZOOMTHRU = 13.84          # in-scene zoom-through

raw = subprocess.run(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'], stdout=subprocess.PIPE).stdout
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3); N = len(F)
TR = pickle.load(open(TRACK, 'rb'))
TKEYS = np.array(sorted(TR))

def layers_at(s):
    """masks (float HxW) for main character, other people, cars at source time s"""
    fi = int(round(s*SFPS)); k = TKEYS[np.argmin(np.abs(TKEYS - fi))]
    main = np.zeros((640, 360), np.float32); ppl = main.copy(); car = main.copy(); box = None
    for it in TR[k]:
        m = it['mask'].astype(np.float32)/255
        if it['cls'] == 0:
            if it['id'] in MAIN_IDS:
                main = np.maximum(main, m); box = it['box']
            else: ppl = np.maximum(ppl, m)
        elif it['conf'] > 0.3:
            car = np.maximum(car, m)
    up = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return up(main), up(ppl), up(car), box

# main character centre track (smoothed) for reframing
centers = {}
for k in TKEYS:
    for it in TR[k]:
        if it['cls'] == 0 and it['id'] in MAIN_IDS:
            b = it['box']; centers[k/SFPS] = ((b[0]+b[2])/2, b[1] + (b[3]-b[1])*0.38)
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
            L = b-a; A = 0.62 if L > 0.45 else (0.4 if L > 0.25 else 0.0); u = (t-a)/L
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
FRAMES = [(1.0, 0.0, 0.0), (1.38, 1.0, 0.0), (1.18, 0.6, 2.0), (1.0, 0.0, 0.0)]
SNAP = 0.075
def framing(t):
    """eased snap between framings on each beat, centred on the main character"""
    i = beat_idx(t)
    if i < 0 or t >= DUR: return 1.0, 0.0, 0.0
    cur = FRAMES[i % 4]; prv = FRAMES[(i-1) % 4] if i > 0 else FRAMES[0]
    # no tight framing right around scene cuts / special moves
    def ok(tt): return all(abs(tt-c) > 0.35 for c in CUTS) and abs(tt-SPIN360) > 0.3 and abs(tt-ZOOMTHRU) > 0.3
    if not ok(BEATS[i]): cur = FRAMES[0]
    if i > 0 and not ok(BEATS[i-1]): prv = FRAMES[0]
    u = ease_snap((t-BEATS[i])/SNAP)
    return tuple(p + (c-p)*u for p, c in zip(prv, cur))

def camera(t):
    if t >= DUR:
        u = (t-DUR)/TAIL; return 1.2 - 0.16*ease_out(u), -1.5*ease_out(u), 0.0, 0.0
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
        dt = t-b
        if 0 <= dt < 1.2:
            strong = (i % 4 == 0); sgn = 1 if (i//2) % 2 else -1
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
    o = cv2.dilate(mb, KER[width]) - (cv2.dilate(mb, KER[inner_gap]) if inner_gap else mb)
    return cv2.GaussianBlur(o.astype(np.float32), (0, 0), 0.7)

def draw_outlines(img, t, s, lv_main, lv_ppl, lv_car, spot_d, reveal=1.0):
    mm, pp, cc, _ = layers_at(s)
    out = img
    if spot_d > 0.01:                                           # spotlight: world dims around everyone
        allm = np.clip(mm + pp, 0, 1); allm = cv2.GaussianBlur(allm, (0, 0), 2)[..., None]
        gray = (0.2126*img[...,0]+0.7152*img[...,1]+0.0722*img[...,2])[..., None]
        world = cv2.GaussianBlur(img*0.35 + gray*0.65, (0, 0), 3.5)*0.4
        out = img*(1-spot_d) + (world*(1-allm) + img*allm)*spot_d
    fld = rgb_field(t, 1.4, 900)
    glow_acc = np.zeros((H, W), np.float32)
    line_acc = np.zeros((H, W), np.float32)
    for m, lv, wd, gl in ((cc, lv_car, 1, 0.8), (pp, lv_ppl, 2, 1.1), (mm, lv_main, 3, 1.8)):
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
    g1 = cv2.GaussianBlur(glow_acc, (0, 0), 5); g2 = cv2.GaussianBlur(glow_acc, (0, 0), 16)
    glow = (g1*1.4 + g2*1.8)[..., None]*fld
    # chromatic offset on the line itself for that RGB-split look
    la = line_acc[..., None]
    shifted = np.dstack([np.roll(line_acc, 2, 1), line_acc, np.roll(line_acc, -2, 1)])
    out = out + glow*0.9
    out = out*(1-la) + np.maximum(fld*1.15, 0.0)*la + (shifted - la)*0.5*fld
    # main character: second thin white core line for definition
    if lv_main > 0.02:
        core = outline(mm, 1)
        if core is not None: out = out + core[..., None]*0.55*lv_main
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
        s0 = DUR - 2/SFPS; img = sf(s0).astype(np.float32)/255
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
    img = draw_outlines(img, t, s0, lv_main, lv_ppl, lv_car, spot_d, reveal)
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
    bloom = sum(0.3*math.exp(-abs(t-c)*30) for c in CUTS + [SPIN360, ZOOMTHRU])
    if bloom > 0.01:
        sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
        y = y*(1+bloom*0.5) + cv2.resize(sm, (W, H))*bloom
    if t < 0.2: y = y*ease_out(t/0.2)
    if t >= DUR: y = y*(1-ease_in((t-DUR-0.35)/(TAIL-0.35)))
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
    if t >= DUR: bar = max(bar, ease_out((t-DUR)/0.4))
    if bar > 0.005:
        bh = int(H*0.085*bar)
        y[:bh] = 0; y[H-bh:] = 0
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 120 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
