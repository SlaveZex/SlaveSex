"""Build a trap/R&B beat around a spoken/sung vocal, keeping the vocal's original timing (lip-sync)."""
import sys, numpy as np, librosa, soundfile as sf
from scipy import signal

SRC, OUT = sys.argv[1], sys.argv[2]
SR = 44100
voc, _ = librosa.load(SRC, sr=SR, mono=True)
N = len(voc); DUR = N/SR
BPM = 92.3*1.5; BEAT = 60/BPM; S16 = BEAT/4; BAR = BEAT*4
T0 = 0.998 % BEAT                      # grid phase from beat tracking
rng = np.random.default_rng(11)

def bf(x, f, kind, order=2):
    sos = signal.butter(order, f, kind, fs=SR, output='sos'); return signal.sosfilt(sos, x)
def peq(x, f, gain_db, q=1.0):           # RBJ peaking EQ
    A = 10**(gain_db/40); w = 2*np.pi*f/SR; al = np.sin(w)/(2*q)
    b = [1+al*A, -2*np.cos(w), 1-al*A]; a = [1+al/A, -2*np.cos(w), 1-al/A]
    return signal.lfilter(np.array(b)/a[0], np.array(a)/a[0], x)
def env_follow(x, att=0.005, rel=0.12):
    e = np.abs(x); out = np.zeros_like(e); ga = np.exp(-1/(att*SR)); gr = np.exp(-1/(rel*SR)); v = 0.0
    # block-wise for speed
    hop = 64; eb = e[:len(e)//hop*hop].reshape(-1, hop).max(1); ob = np.zeros_like(eb)
    ga, gr = np.exp(-hop/(att*SR)), np.exp(-hop/(rel*SR))
    for i, s in enumerate(eb):
        v = ga*v+(1-ga)*s if s > v else gr*v+(1-gr)*s; ob[i] = v
    out[:len(ob)*hop] = np.repeat(ob, hop); out[len(ob)*hop:] = ob[-1] if len(ob) else 0
    return out
def compress(x, thr_db=-24, ratio=3.5, att=0.004, rel=0.09, makeup_db=0):
    e = env_follow(x, att, rel) + 1e-9; ed = 20*np.log10(e)
    gr = np.minimum(0, (thr_db-ed)*(1-1/ratio)); return x*10**((gr+makeup_db)/20)
def ir(sec=2.2, damp=4000, pre=0.012):
    n = int(sec*SR); t = np.arange(n)/SR
    L = rng.normal(0, 1, n)*np.exp(-t*3.2/sec*2.3); R = rng.normal(0, 1, n)*np.exp(-t*3.2/sec*2.3)
    L, R = bf(L, damp, 'low'), bf(R, damp, 'low'); p = int(pre*SR)
    L = np.concatenate([np.zeros(p), L]); R = np.concatenate([np.zeros(p), R])
    return L/np.abs(L).sum()*25, R/np.abs(R).sum()*25
IRL, IRR = ir()
def reverb(x):
    return signal.fftconvolve(x, IRL)[:len(x)], signal.fftconvolve(x, IRR)[:len(x)]

L = np.zeros(N + SR*3); R = np.zeros_like(L); NN = len(L)
def add(sig, t, gain=1.0, pan=0.0, bus=None):
    i = int(round(t*SR))
    if i >= NN or i + len(sig) <= 0: return
    if i < 0: sig = sig[-i:]; i = 0
    sig = sig[:NN-i]; gl, gr = np.cos((pan+1)*np.pi/4)*1.414, np.sin((pan+1)*np.pi/4)*1.414
    (bus or (L, R))[0][i:i+len(sig)] += sig*gain*gl; (bus or (L, R))[1][i:i+len(sig)] += sig*gain*gr

def mid(m): return 440*2**((m-69)/12)
# ---------------- instruments
def kick():
    t = np.arange(int(0.5*SR))/SR
    f = 56 + 110*np.exp(-t*38); ph = 2*np.pi*np.cumsum(f)/SR
    body = np.sin(ph)*np.exp(-t*7.5)
    click = bf(rng.normal(0, 1, len(t)), 3000, 'high')*np.exp(-t*260)*0.35
    return np.tanh((body+click)*1.6)*0.9
def clap():
    t = np.arange(int(0.45*SR))/SR; n = rng.normal(0, 1, len(t))
    e = np.zeros_like(t)
    for d in (0, 0.009, 0.019, 0.028): e += (t >= d)*np.exp(-np.clip(t-d, 0, None)*(130 if d < 0.028 else 18))
    x = bf(bf(n, 900, 'high'), 7000, 'low')*e
    body = np.sin(2*np.pi*190*t)*np.exp(-t*30)*0.4
    return (x*0.55+body)*0.8
def hat(open_=False, vel=1.0):
    t = np.arange(int((0.25 if open_ else 0.06)*SR))/SR
    x = bf(rng.normal(0, 1, len(t)), 7500, 'high', 4)*np.exp(-t*(14 if open_ else 90))
    return x*0.45*vel
def b808(note, dur, glide_from=None):
    t = np.arange(int(dur*SR))/SR; f = np.full(len(t), mid(note))
    if glide_from is not None: f = mid(note) + (mid(glide_from)-mid(note))*np.exp(-t*22)
    ph = 2*np.pi*np.cumsum(f)/SR
    x = np.sin(ph) + 0.18*np.sin(2*ph) + 0.06*np.sin(3*ph)       # harmonics so it's heard naturally on phones
    a = np.minimum(1, t/0.004)*np.exp(-t*1.1); rel = np.minimum(1, (dur-t)/0.03)
    return np.tanh(x*a*rel*1.3)*0.55
def saw(f, t, det):
    out = 0
    for d in det: out = out + 2*((t*f*d) % 1)-1
    return out/len(det)
def pad_chord(notes, dur):
    t = np.arange(int(dur*SR))/SR; x = 0
    for n in notes: x = x + saw(mid(n), t + rng.random(), (0.993, 1.0, 1.007))
    x = bf(x, 1500, 'low', 2)
    a = np.minimum(1, t/0.35)*np.minimum(1, (dur-t)/0.4)
    return x*a*0.13
def bell(note, dur=1.2):
    t = np.arange(int(dur*SR))/SR; f = mid(note)
    x = np.sin(2*np.pi*f*t + 1.6*np.sin(2*np.pi*f*3.5*t)*np.exp(-t*6))*np.exp(-t*3.2)
    return x*np.minimum(1, t/0.003)*0.16
def noise_riser(dur):
    t = np.arange(int(dur*SR))/SR; n = rng.normal(0, 1, len(t)); out = np.zeros_like(n)
    for k in range(8):   # sweeping bandpass approximated per chunk
        a, b = k*len(t)//8, (k+1)*len(t)//8
        out[a:b] = bf(n, 400*2**(k*0.7), 'high')[a:b]
    return out*(t/dur)**2.2*0.22
def impact():
    t = np.arange(int(1.6*SR))/SR
    boom = np.sin(2*np.pi*(45+60*np.exp(-t*20))*t)*np.exp(-t*3)
    return np.tanh(boom*1.4)*0.6

# ---------------- vocal: clean, compress, presence, space
v = bf(voc, 85, 'high', 2)
v = peq(v, 300, -2.5, 1.0); v = peq(v, 3200, 3.0, 0.9); v = peq(v, 9000, 2.0, 0.7)
v = compress(v, -26, 4, 0.003, 0.08); v = compress(v, -14, 8, 0.001, 0.05)
v = v/np.abs(v).max()*0.8
venv = env_follow(v, 0.01, 0.25); vact = venv > 0.05

# phrase ends (for delay throws)
ph_end = [3.18, 10.4, 12.89, 18.23, 21.32, 23.01, 30.51]

# ================= PHONK arrangement
def sq(f, t): return np.sign(np.sin(2*np.pi*f*t))
def cowbell(note, dur=0.32, vel=1.0):
    t = np.arange(int(dur*SR))/SR; f = mid(note)
    x = sq(f, t)*0.6 + sq(f*1.48, t)*0.4
    x = bf(bf(x, f*0.9, 'high', 2), f*6, 'low', 2)
    e = np.exp(-t*9)*0.7 + np.exp(-t*60)*0.3
    return np.tanh(x*e*1.8)*0.22*vel
def pkick():
    t = np.arange(int(0.35*SR))/SR
    f = 58 + 140*np.exp(-t*45); x = np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*9)
    x += bf(rng.normal(0, 1, len(t)), 2500, 'high')*np.exp(-t*300)*0.5
    return np.tanh(x*3.0)*0.75                    # hard, clipped phonk kick
def p808(note, dur):
    t = np.arange(int(dur*SR))/SR; f = mid(note)*(1 + 0.6*np.exp(-t*30))
    x = np.sin(2*np.pi*np.cumsum(f)/SR)
    a = np.minimum(1, t/0.003)*np.exp(-t*1.6)*np.minimum(1, (dur-t)/0.02)
    x = np.tanh(x*a*4.0)                          # distortion -> audible mids, not boomy sub
    return bf(x, 2200, 'low', 2)*0.42
def snare():
    t = np.arange(int(0.3*SR))/SR
    n = bf(rng.normal(0, 1, len(t)), 1500, 'high')*np.exp(-t*22)
    body = np.sin(2*np.pi*(200+60*np.exp(-t*40))*t)*np.exp(-t*25)
    return np.tanh((n*0.7+body*0.6)*1.5)*0.6
def dark_pad(notes, dur):
    t = np.arange(int(dur*SR))/SR; x = 0
    for n in notes: x = x + saw(mid(n), t+rng.random(), (0.99, 1.0, 1.01))
    x = bf(x, 900, 'low', 2)*(1 + 0.25*np.sin(2*np.pi*0.5*t))
    return x*np.minimum(1, t/0.6)*np.minimum(1, (dur-t)/0.5)*0.11

nbars = int((DUR-T0)/BAR) + 2
DROP = T0 + BAR*2
pad = (np.zeros(NN), np.zeros(NN)); drums = (np.zeros(NN), np.zeros(NN)); bass = (np.zeros(NN), np.zeros(NN))
mel = (np.zeros(NN), np.zeros(NN)); voxc = (np.zeros(NN), np.zeros(NN))
K, SN = pkick(), snare()
ROOTS = [45, 45, 41, 43]                          # A A F G (low octave)
PADS = [[57, 60, 64], [57, 60, 64], [53, 57, 60], [55, 58, 62]]
# drift-phonk cowbell riff (16 steps, A minor / phrygian flavor)
RIFF_A = [(0, 69), (2, 69), (3, 72), (4, 70), (6, 69), (8, 67), (10, 69), (11, 72), (12, 74), (14, 72)]
RIFF_B = [(0, 76), (2, 74), (3, 72), (4, 70), (6, 69), (8, 70), (10, 69), (11, 67), (12, 65), (14, 64)]
KP = [0, 3, 7, 10, 11]
kicks = []
for b in range(-1, nbars):
    bt = T0 + b*BAR
    if bt > DUR+0.3: break
    i4 = b % 4
    add(dark_pad(PADS[i4], BAR+0.05), bt, 1.0, 0, pad)
    full = DROP-1e-3 <= bt < DUR-0.2
    brk = b in (10,)                               # one-bar breath
    riff = RIFF_A if (b//2) % 2 == 0 else RIFF_B
    for s, n in riff:
        if bt+s*S16 < DUR:
            add(cowbell(n + (0 if i4 < 2 else (-4 if i4 == 2 else -2)), vel=1.0 if full else 0.7), bt+s*S16, 1.0, -0.25 if s % 4 else 0.25, mel)
    if full and not brk:
        for s in KP:
            kicks.append(bt+s*S16); add(K, bt+s*S16, 1.0, 0, drums)
            nxt = [x for x in KP if x > s] + [16]
            add(p808(ROOTS[i4], (nxt[0]-s)*S16+0.01), bt+s*S16, 1.0, 0, bass)
        for s in (4, 12): add(SN, bt+s*S16, 1.0, 0, drums)
        for s in range(16):
            v_ = 1.0 if s % 2 == 0 else 0.55
            add(hat(vel=v_), bt+s*S16, 1.0, 0.3, drums)
        for s in (2, 6, 10, 14): add(hat(True, 0.55), bt+s*S16, 1.0, -0.3, drums)
        if b % 4 == 3:
            for j in range(8): add(hat(vel=0.4+0.07*j), bt+12*S16+j*S16/2, 1.0, 0.1, drums)   # 1/32 roll
    elif bt < DROP:
        for s in range(0, 16, 4): add(hat(vel=0.5), bt+s*S16, 1.0, 0.3, drums)
    if brk:
        add(impact(), bt+BAR, 0.8, 0, drums)
add(noise_riser(BAR*0.95), DROP-BAR*0.95, 1.0, 0, drums)
add(impact(), DROP, 1.0, 0, drums)

# ---------------- mix
SC = np.ones(NN)
for kt in kicks:
    i = int(kt*SR); n = int(0.16*SR); t = np.arange(n)/SR; seg = SC[i:i+n]
    seg[:] = np.minimum(seg, 1-0.6*np.exp(-t*20)[:len(seg)])
vd = np.clip(np.concatenate([venv, np.zeros(NN-N)])/0.25, 0, 1); duck = 1-0.3*vd
for bus, g in ((pad, 1.0), (mel, 1.0)):
    bus[0][:] *= SC*duck*g; bus[1][:] *= SC*duck*g
for ch in (0, 1):
    pad[ch][:] = peq(pad[ch], 1200, -3, 0.8); mel[ch][:] = peq(mel[ch], 2500, -2, 1.0)
vv = np.concatenate([v, np.zeros(NN-N)])
throw = np.zeros(NN)
for e in ph_end:
    a, b2 = int((e-0.3)*SR), int(e*SR); throw[a:b2] = vv[a:b2]*np.hanning(b2-a)**0.5
dl = int(BEAT*0.75*SR); dL = np.zeros(NN); dR = np.zeros(NN)
for k in range(1, 5):
    (dL if k % 2 else dR)[k*dl:] += bf(throw, 2500, 'low')[:NN-k*dl]*0.5**k
rvL, rvR = reverb(vv*0.5 + throw*0.8)
crL, crR = reverb(mel[0]+mel[1])
L += vv*1.35 + rvL*0.14 + dL*0.35 + pad[0] + drums[0]*0.85 + bass[0]*0.48 + mel[0] + crL*0.2
R += vv*1.35 + rvR*0.14 + dR*0.35 + pad[1] + drums[1]*0.85 + bass[1]*0.48 + mel[1] + crR*0.2
for ch in (L, R):
    ch[:] = bf(ch, 40, 'high', 4); ch[:] = peq(ch, 60, -3, 0.9); ch[:] = peq(ch, 110, -2.5, 0.8)
    ch[:] = peq(ch, 4500, 2.0, 0.7)
mx = np.stack([L, R], 1)[:int((DUR+0.2)*SR)]
fade = int(0.15*SR); mx[-fade:] *= np.linspace(1, 0, fade)[:, None]
mx = mx/np.abs(mx).max()*0.9
sf.write(OUT, mx.astype(np.float32), SR)
print('ok', round(len(mx)/SR, 2))
