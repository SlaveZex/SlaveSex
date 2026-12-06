import cv2, numpy as np, json, sys
from ultralytics import YOLO, SAM
yolo = YOLO('yolo11m-seg.pt'); sam = SAM('sam2.1_b.pt')
B_R = [(1.6,2.55),(3.2,4.12),(4.8,5.75),(6.45,7.38),(8.08,8.98),(9.0,10.6),(10.9,11.4),(11.7,12.2),(12.3,12.6),(12.7,13.0)]
A_R = [(12.65,13.55),(10.4,11.25),(7.55,8.45),(16.5,17.05),(18.85,19.75),(14.85,15.55),(11.45,12.35),(9.85,10.35),(2.95,3.45),(17.0,17.3),(12.95,13.2)]
def frames(path, ranges):
    want = set()
    for a, b in ranges:
        for i in range(int(a*60)//2*2, int(b*60)+3, 2): want.add(i)
    cap = cv2.VideoCapture(path); i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i in want: yield i, f
        i += 1
def run(path, cls, ranges, pick):
    out = {}; prev = None; last_i = -99
    for i, f in frames(path, ranges):
        if i - last_i > 4: prev = None
        last_i = i
        r = yolo.predict(f, classes=cls, conf=0.3, verbose=False, imgsz=960)[0]
        bx = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        if not len(bx): continue
        def iou(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            I = max(0, x2-x1)*max(0, y2-y1); return I/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I+1e-6)
        if prev is None: k = pick(bx)
        else: k = int(np.argmax([iou(prev, b) for b in bx]))
        prev = bx[k]
        m = sam(f, bboxes=[bx[k].tolist()], verbose=False)[0].masks.data[0].cpu().numpy().astype(np.uint8)*255
        out[i] = (m, bx[k])
        if len(out) % 20 == 0: print(path, len(out), flush=True)
    return out
def pick_person(bx):
    return int(np.argmax([(b[3]-b[1]) - abs((b[0]+b[2])/2-360)*0.5 for b in bx]))
def pick_car(bx):
    return int(np.argmax([(b[2]-b[0])*(b[3]-b[1]) - abs((b[0]+b[2])/2-360)*200 for b in bx]))
for name, path, cls, R, pk in (('B', 'v2/B60.mp4', [0], B_R, pick_person), ('A', 'v2/A60.mp4', [2, 7], A_R, pick_car)):
    o = run(path, cls, R, pk); ks = sorted(o)
    np.savez_compressed(f'v2/sam{name}.npz', idx=np.array(ks), m=np.stack([o[k][0] for k in ks]), box=np.stack([o[k][1] for k in ks]))
    print(name, len(ks), flush=True)
