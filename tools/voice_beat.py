"""Build a trap/R&B beat around a spoken/sung vocal, keeping the vocal's original timing (lip-sync)."""
import sys, numpy as np, librosa, soundfile as sf
from scipy import signal

SRC, OUT = sys.argv[1], sys.argv[2]
SR = 44100
voc, _ = librosa.load(SRC, sr=SR, mono=True)
N = len(voc); DUR = N/SR
BPM = 92.3; BEAT = 60/BPM; S16 = BEAT/4; BAR = BEAT*4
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

# ---------------- arrangement
CH = [(57, [57, 60, 64, 69]), (53, [53, 57, 60, 65]), (48, [55, 60, 64, 67]), (55, [55, 59, 62, 67])]   # Am F C G
nbars = int((DUR - T0)/BAR) + 2
DROP = T0 + BAR*1                          # full beat from bar 2
pad = (np.zeros(NN), np.zeros(NN)); drums = (np.zeros(NN), np.zeros(NN)); bass = (np.zeros(NN), np.zeros(NN))
mel = (np.zeros(NN), np.zeros(NN))
K, C = kick(), clap()
KPAT = [0, 6, 10]; KPAT2 = [0, 3, 10, 13]
for b in range(-1, nbars):
    bt = T0 + b*BAR
    if bt > DUR + 0.5: break
    root, ch = CH[b % 4]
    add(pad_chord(ch, BAR+0.05), bt, 1.0, 0, pad)
    add(pad_chord([ch[-1]+12], BAR+0.05), bt, 0.6, 0.6, pad)
    full = bt >= DROP - 1e-3 and bt < DUR - 0.2
    breakdown = 6 <= b < 7                  # short breath mid-track
    if full and not breakdown:
        kp = KPAT if b % 2 == 0 else KPAT2
        for s in kp:
            add(K, bt+s*S16, 1.0, 0, drums)
            nl = [x for x in kp if x > s] + [16]; d = (nl[0]-s)*S16
            add(b808(root-12 if root > 50 else root, d+0.02, glide_from=(root-12+5 if s == 13 else None)), bt+s*S16, 1.0, 0, bass)
        for s in (4, 12): add(C, bt+s*S16, 1.0, 0, drums)
        # hats: 8ths with trap rolls
        for s in range(0, 16, 2):
            add(hat(vel=0.8 if s % 4 else 1.0), bt+s*S16, 1.0, 0.25, drums)
        if b % 2 == 1:
            for j in range(6): add(hat(vel=0.5+0.08*j), bt+14*S16+j*S16/3, 1.0, -0.2, drums)   # triplet roll
        else:
            for j in range(4): add(hat(vel=0.6), bt+11*S16+j*S16/2, 1.0, -0.2, drums)
        add(hat(True, 0.7), bt+15*S16, 1.0, 0.4, drums)
    elif bt < DROP:
        for s in (0, 8): add(hat(vel=0.5), bt+s*S16, 1.0, 0.25, drums)
    if breakdown:
        add(K, bt, 0.9, 0, drums); add(b808(root-12, BAR*0.9), bt, 0.9, 0, bass)
    # bell melody: answers in the gaps (pentatonic A minor)
    if b % 2 == 0 or not full:
        for s, n in zip((0, 3, 6, 10, 14), (81, 79, 76, 74, 76) if b % 4 < 2 else (84, 81, 79, 76, 72)):
            add(bell(n), bt+s*S16, 1.0, 0.5 if s % 2 else -0.5, mel)

# riser + impact into the drop
add(noise_riser(BAR*0.95), DROP - BAR*0.95, 1.0, 0, drums)
add(impact(), DROP, 1.0, 0, drums)
add(impact(), T0 + 7*BAR, 0.8, 0, drums)                 # after breakdown
# vocal chop melody in the long gap (23.0 -> 26.4) and outro, using a voiced syllable pitched to the scale
f0, vf, _ = librosa.pyin(librosa.resample(v, orig_sr=SR, target_sr=22050), fmin=120, fmax=600, sr=22050, frame_length=2048)
tt = librosa.times_like(f0, sr=22050)
best = None
for i in range(len(f0)-8):
    if vf[i:i+8].all() and np.nanmin(f0[i:i+8]) > 180 and tt[i] < 29.5:
        sd = np.std(librosa.hz_to_midi(f0[i:i+8]))
        if best is None or sd < best[0]: best = (sd, tt[i], np.nanmedian(f0[i:i+8]))
_, ct, cf = best
chop = v[int(ct*SR):int((ct+0.17)*SR)].copy(); chop *= np.hanning(len(chop))**0.3
cm = librosa.hz_to_midi(cf)
def chop_note(n):
    while n-cm > 9: n -= 12
    while n-cm < -5: n += 12
    return librosa.effects.pitch_shift(chop, sr=SR, n_steps=float(n-cm))
voxc = (np.zeros(NN), np.zeros(NN))
def chop_line(t_start, notes_steps):
    for s, n in notes_steps: add(chop_note(n), t_start+s*S16, 0.9, 0.3 if s % 4 else -0.3, voxc)
gapbar = T0 + round((23.1-T0)/BAR)*BAR
for bstart in (gapbar, T0 + round((30.6-T0)/BAR)*BAR, T0 - BAR + BAR):
    if bstart < DUR + 1:
        chop_line(bstart, [(0, 69), (2, 72), (3, 76), (6, 74), (8, 72), (10, 69), (11, 67), (14, 69)])

# ---------------- mix: sidechain + voice ducking
def kick_sc():
    e = np.zeros(NN)
    for b in range(-1, nbars):
        bt = T0 + b*BAR
        if bt < DROP or bt > DUR: continue
        for s in (KPAT if b % 2 == 0 else KPAT2):
            i = int((bt+s*S16)*SR); n = int(0.22*SR); t = np.arange(n)/SR
            seg = e[i:i+n]; seg[:] = np.maximum(seg, np.exp(-t*14)[:len(seg)])
    return 1 - 0.55*e
SC = kick_sc()
vd = np.concatenate([venv, np.zeros(NN-N)]); vd = np.clip(vd/0.25, 0, 1)
duck = 1 - 0.35*vd                        # music makes room for the voice
for bus, g in ((pad, 0.9), (mel, 0.75), (voxc, 1.0)):
    bus[0][:] *= SC*duck*g; bus[1][:] *= SC*duck*g
bass[0][:] *= SC**0.6; bass[1][:] *= SC**0.6
# pad: cut where the voice lives
for bus in (pad,):
    for ch in (0, 1): bus[ch][:] = peq(bus[ch], 1200, -3.5, 0.8)
# vocal bus with reverb + delay throws
vv = np.concatenate([v, np.zeros(NN-N)])
throw = np.zeros(NN)
for e in ph_end:
    a, b = int((e-0.35)*SR), int(e*SR); throw[a:b] = vv[a:b]*np.hanning(b-a)**0.5
dl = int(BEAT*0.75*SR); dL = np.zeros(NN); dR = np.zeros(NN)
for k in range(1, 5):
    g = 0.5**k
    tgt = dL if k % 2 else dR
    tgt[k*dl:] += bf(throw, 2500, 'low')[:NN-k*dl]*g
rvL, rvR = reverb(vv*0.6 + throw*0.8 + (voxc[0]+voxc[1])*0.3)
bells_rv = reverb(mel[0]+mel[1])
L += vv*1.3 + rvL*0.16 + dL*0.35 + pad[0] + drums[0]*0.85 + bass[0]*0.6 + mel[0] + bells_rv[0]*0.25 + voxc[0]
R += vv*1.3 + rvR*0.16 + dR*0.35 + pad[1] + drums[1]*0.85 + bass[1]*0.6 + mel[1] + bells_rv[1]*0.25 + voxc[1]
# gentle master: low-end tidy (no boomy sub), glue
for ch in (L, R):
    ch[:] = bf(ch, 40, 'high', 4)
    ch[:] = peq(ch, 60, -3, 0.9); ch[:] = peq(ch, 110, -3.5, 0.8); ch[:] = peq(ch, 4500, 2.5, 0.7); ch[:] = peq(ch, 12000, 1.5, 0.7)
mx = np.stack([L, R], 1)
end = int((DUR+0.2)*SR); mx = mx[:end]
fade = int(0.15*SR); mx[-fade:] *= np.linspace(1, 0, fade)[:, None]
mx = mx/np.abs(mx).max()*0.9
sf.write(OUT, mx.astype(np.float32), SR)
print('chop from', round(ct, 2), 'midi', round(cm, 1), 'dur', round(len(mx)/SR, 2))
