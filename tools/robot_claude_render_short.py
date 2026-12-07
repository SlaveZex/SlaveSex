"""Meme edit: 'Can a robot turn a canvas into a masterpiece?' -> robot stares -> Claude art edit."""
import subprocess, sys, math, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

U = '/root/.claude/uploads/78d35f35-d5f6-517d-aa13-213ed0d0e36a/'
MOV = U+'15f953c7-ssstik.io_1796662922942.mp4'
CL = U+'ac1deb78-ssstik.io_1796662947333.mp4'
FONT = '/home/user/SlaveSex/tools/fonts/Anton-Regular.ttf'
OUT = sys.argv[1]
W, H, FPS = 720, 1280, 60
Q_END, SLOW_A, SLOW_B, T2 = 6.6, 6.6, 7.5, 8.0      # question ends; stare (src 6.6-7.5) stretched to 6.6-8.0
CL_DUR = 30.25
END = T2+CL_DUR
CL_BEATS = [2.79,3.41,4.06,4.69,5.34,5.97,6.62,7.24,7.89,8.52,9.17,9.82,10.47,11.1,11.75,12.38,13.03,13.65,14.3,
            14.93,15.58,16.23,16.86,17.51,18.13,18.78,19.44,20.06,20.71,21.34,21.99,22.62,23.27,23.89,24.54,25.19,
            25.82,26.47,27.1,27.73,28.36,28.99,29.62]
CL_CUTS = [2.133,2.767,3.1,3.733,4.067,4.7,5.333,7.267,7.9,8.533,9.167,9.5,9.833,13.033,13.667,13.967,14.3,14.933,
           15.567,17.5,18.133,18.767,19.1,19.433,20.7,21.367,22.0,25.833,26.467,26.767,27.1,27.433]

def read_all(path, t0, t1, size):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t0), '-t', str(t1-t0), '-i', path, '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-r', '30', '-'], stdout=subprocess.PIPE).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)
MF = read_all(MOV, 0, 7.6, (576, 1024))
CF = read_all(CL, 0, CL_DUR+0.1, (960, 720))

def mframe(s):                      # blended frame for smooth slow motion
    x = s*30; i = int(x); f = x-i; i = min(i, len(MF)-2)
    a = MF[i].astype(np.float32); b = MF[i+1].astype(np.float32)
    return cv2.resize((a*(1-f)+b*f)/255, (W, H), interpolation=cv2.INTER_CUBIC)
def cframe(s):
    i = min(max(int(s*30), 0), len(CF)-1); return CF[i]

def clamp01(x): return min(max(x, 0.0), 1.0)
def ease_in(x): x = clamp01(x); return x**3
def ease_out(x): x = clamp01(x); return 1-(1-x)**3
def ease_io(x): x = clamp01(x); return x*x*(3-2*x)
def punch(dt, rise=55, fall=8): return (1-math.exp(-dt*rise))*math.exp(-dt*fall) if dt >= 0 else 0.0
def warp(img, z, ang=0.0, dx=0.0, dy=0.0, cx=W/2, cy=H/2):
    M = cv2.getRotationMatrix2D((cx, cy), ang, z); M[0, 2] += dx; M[1, 2] += dy
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx-W/2)/(W/2))**2+((yy-H/2)/(H/2))**2)
VIG = np.clip(1.08-0.3*rr**2, 0.5, 1)[..., None].astype(np.float32)
rng = np.random.default_rng(3)

# vertical layout for the 4:3 Claude video: blurred fill + large centered panel
PH = 860; PW = int(960*PH/720); PY = (H-PH)//2-20
FEATHER = np.ones((PH, W), np.float32)
for k in range(14):
    a = (k+1)/15; FEATHER[k, :] = np.minimum(FEATHER[k, :], a); FEATHER[PH-1-k, :] = np.minimum(FEATHER[PH-1-k, :], a)
def claude_layout(fr):
    f = fr.astype(np.float32)/255
    bg = cv2.resize(f, (int(960*H/720), H))[:, (int(960*H/720)-W)//2:][:, :W]
    bg = cv2.GaussianBlur(cv2.resize(bg, (W//4, H//4)), (0, 0), 6); bg = cv2.resize(bg, (W, H))*0.42
    p = cv2.resize(f, (PW, PH), interpolation=cv2.INTER_CUBIC)[:, (PW-W)//2:(PW-W)//2+W]
    out = bg.copy()
    sh = np.zeros((H, W), np.float32); sh[PY:PY+PH] = 1; sh = cv2.GaussianBlur(sh, (0, 0), 18)
    out *= (1-0.5*sh)[..., None]
    fe = FEATHER[..., None]
    out[PY:PY+PH] = out[PY:PY+PH]*(1-fe)+p*fe
    return out

def text_img(s, size):
    f = ImageFont.truetype(FONT, size); w = int(f.getlength(s))+40
    im = Image.new('L', (w, size+40), 0); ImageDraw.Draw(im).text((20, 10), s, font=f, fill=255)
    return np.array(im).astype(np.float32)/255
CAP = text_img('CLAUDE:', 104)
def overlay_text(img, t_rel):
    if not (0 <= t_rel < 1.9): return img
    pop = ease_out(t_rel/0.18); fade = 1-ease_in((t_rel-1.65)/0.25)
    z = 1.25-0.25*pop
    m = CAP; h, w = m.shape
    m = cv2.resize(m, (int(w*z), int(h*z))); h, w = m.shape
    x0, y0 = (W-w)//2, PY-h-12
    if y0 < 0: y0 = 0
    a = m*pop*fade
    shadow = cv2.GaussianBlur(a, (0, 0), 6)*0.7
    reg = img[y0:y0+h, x0:x0+w]
    reg *= (1-shadow)[..., None]
    col = np.array([0.85, 0.47, 0.34], np.float32)     # warm clay accent
    reg[:] = reg*(1-a[..., None])+a[..., None]*np.array([1, 1, 1], np.float32)
    # thin accent underline
    ul = img[y0+h-6:y0+h-2, x0+20:x0+20+int((w-40)*pop)]
    ul[:] = ul*(1-fade)+col*fade
    return img

def glitch(img, amt, seed):
    r = np.random.default_rng(seed); out = img.copy()
    for _ in range(int(6*amt)+1):
        y = r.integers(0, H-40); h = r.integers(8, 60); s = int(r.integers(-60, 60)*amt)
        out[y:y+h] = np.roll(out[y:y+h], s, axis=1)
    o = int(14*amt)
    return np.dstack([np.roll(out[..., 0], o, 1), out[..., 1], np.roll(out[..., 2], -o, 1)])


SPD = 1.12; QS = 0.25                                   # question sped up a bit, starts right on the first word
P1 = (6.6-QS)/SPD                                       # 5.67
STARE = 0.8; T2 = P1+STARE
A0 = 16.86; BEAT = 0.6455                               # music from the full-energy part to the end
SEGS = [(2, 0.0, 1.2), (2, 2.2, 2.0), (2, 5.4, 1.5), (1, 7.9, 2.0), (1, 9.9, 1.6), (2, 11.2, 1.5), (2, 13.1, 1.5),
        (2, 15.6, 1.5), (2, 17.6, 1.5), (1, 19.5, 2.0), (1, 20.8, 1.6), (2, 22.0, 1.5)]
SEG = []; t0 = 0.0
for nb, s0, sp in SEGS:
    SEG.append((t0, t0+nb*BEAT, s0, sp)); t0 += nb*BEAT
CL_LEN = 30.25-A0
SEG.append((t0, CL_LEN, 27.3, 1.0))
CUTS2 = [s[0] for s in SEG[1:]]
BEATS2 = [k*BEAT for k in range(int(CL_LEN/BEAT)+1)]
END = T2+CL_LEN
PHR = [0.33, 3.33, 4.67, 6.0]                           # subtitle phrase changes (source time)
def seg_at(tc):
    for s in SEG:
        if s[0] <= tc < s[1]: return s
    return SEG[-1]

enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                        '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p', OUT], stdin=subprocess.PIPE)
nout = int(END*FPS)
KR = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else range(nout)
for k in KR:
    t = k/FPS
    if t < T2:
        if t < P1:
            src = QS+t*SPD; img = mframe(src)
            z = 1.1+0.08*ease_io(t/P1); dx = 0.0
            for i, p in enumerate(PHR):
                dt = (src-p)/SPD
                if 0 <= dt < 0.8:
                    big = i == 3; z += (0.12 if big else 0.06)*punch(dt, 60, 6)
                    dx += (10 if big else 5)*math.exp(-dt*8)*math.sin(dt*80)
            y = warp(img, z, 0, dx)
        else:
            u = (t-P1)/STARE
            img = mframe(6.6+0.9*u)
            l = img.mean(2, keepdims=True); img = img*(1-0.6*u)+l*0.6*u
            z = 1.2+0.6*ease_in(u)
            y = warp(img, z, 0, 0, 0, W*0.42, H*0.47)*(1-0.25*u)
            if u > 0.7: y = glitch(y, (u-0.7)/0.3, k)
        if t < 0.1: y = y*ease_out(t/0.1)
    else:
        tc = t-T2
        a, b, s0, sp = seg_at(tc)
        def img_at(tt):
            return claude_layout(cframe(s0+(tt-a)*sp))
        z = 1.0; dx = dy = ang = 0.0
        for i, bt in enumerate(BEATS2):
            dt = tc-bt
            if 0 <= dt < 0.8: z += (0.07 if i % 2 == 0 else 0.03)*punch(dt)
        ci = CUTS2.index(a) if a in CUTS2 else -1
        for j, c in enumerate(CUTS2):                 # alternate transition styles on cuts
            dt = tc-c
            if -0.1 <= dt < 0.35:
                kind = j % 3
                if dt < 0:
                    v = ease_in((dt+0.1)/0.1)
                    if kind == 0: dx -= 0.35*W*v
                    elif kind == 1: z *= 1+0.5*v
                    else: ang += 14*v
                else:
                    v = 1-ease_out(dt/0.35)
                    if kind == 0: dx += 0.35*W*v
                    elif kind == 1: z *= 1+0.5*v
                    else: ang -= 14*v
                    e = math.exp(-dt*9); dy += 8*e*math.cos(dt*70)
        if tc < 0.8:
            e = math.exp(-tc*6); z += 0.18*punch(tc, 60, 4); dx += 16*e*math.sin(tc*90); dy += 12*e*math.cos(tc*77)
        base = img_at(tc)
        # motion blur when moving fast
        n = 1
        for c in CUTS2:
            if -0.1 <= tc-c < 0.2: n = 5
        acc = 0
        for j in range(n):
            frac = j/max(n-1, 1)*0.012
            zz = z*(1+frac*(1 if z > 1.05 else 0)); dxx = dx*(1-frac*6) if n > 1 else dx; aa = ang*(1-frac*6) if n > 1 else ang
            zz = max(zz, math.cos(math.radians(abs(aa)))+(H/W)*math.sin(math.radians(abs(aa))), 1+2*abs(dxx)/W)*1.0
            acc = acc+warp(base, zz*1.01, aa, dxx, dy)
        y = acc/n
        ca = 0.006*sum(math.exp(-(tc-c)*10) for c in CUTS2 if tc >= c)+0.012*math.exp(-tc*5)
        if ca > 0.0008:
            R = cv2.warpAffine(y[..., 0], cv2.getRotationMatrix2D((W/2, H/2), 0, 1+ca), (W, H), borderMode=cv2.BORDER_REFLECT)
            B = cv2.warpAffine(y[..., 2], cv2.getRotationMatrix2D((W/2, H/2), 0, 1-ca), (W, H), borderMode=cv2.BORDER_REFLECT)
            y = np.dstack([R, y[..., 1], B])
        fl = 0.9*math.exp(-tc*12)+sum(0.3*math.exp(-(tc-c)*16) for c in CUTS2 if tc >= c)
        if fl > 0.005:
            sm = cv2.GaussianBlur(cv2.resize(y, (W//4, H//4)), (0, 0), 10)
            y = y*(1+fl*0.4)+cv2.resize(sm, (W, H))*fl*0.8
        y = overlay_text(np.ascontiguousarray(y), tc-0.08)
        if tc > CL_LEN-0.25: y = y*(1-ease_in((tc-CL_LEN+0.25)/0.25))
    y = y*VIG+cv2.resize(rng.normal(0, 0.012, (H//2, W//2)).astype(np.float32), (W, H))[..., None]
    enc.stdin.write((np.clip(y, 0, 1)*255+0.5).astype(np.uint8).tobytes())
    if k % 240 == 0: print(k, '/', nout, file=sys.stderr, flush=True)
enc.stdin.close(); enc.wait()
print('T2', T2, 'END', END)
