import pickle, numpy as np, cv2
from ultralytics import SAM
TR = pickle.load(open('seg/track_m.pkl', 'rb'))
m = SAM('sam2.1_b.pt')
cap = cv2.VideoCapture('src60.mp4'); i = 0; out = {}
def clean(mk):
    mb = (mk > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mb)
    if n <= 1: return mb
    keep = np.zeros_like(mb); big = st[1:, cv2.CC_STAT_AREA].max()
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] >= max(1500, 0.08*big): keep[lab == j] = 1
    # fill small holes
    inv = 1 - keep; n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
    for j in range(1, n2):
        if st2[j, cv2.CC_STAT_AREA] < 800: keep[lab2 == j] = 1
    return keep
while True:
    ok, fr = cap.read()
    if not ok: break
    if i % 2 == 0:
        its = [it for it in TR.get(i, []) if it['cls'] == 0 or it['conf'] > 0.45]
        items = []
        if its:
            r = m(fr, bboxes=[it['box'] for it in its], verbose=False)[0]
            for it, mk in zip(its, r.masks.data.cpu().numpy()):
                items.append(dict(cls=it['cls'], box=it['box'], id=it['id'], conf=it['conf'], mask=(clean(mk)*255).astype(np.uint8)))
        out[i] = items
        if i % 40 == 0: print(i, flush=True)
    i += 1
pickle.dump(out, open('seg/track_sam.pkl', 'wb')); print('done')
