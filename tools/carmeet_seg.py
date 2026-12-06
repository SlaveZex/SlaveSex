import cv2, numpy as np
from ultralytics import YOLO
m = YOLO('yolo11m-seg.pt'); cap = cv2.VideoCapture('v2/B60.mp4'); out = {}; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 2 == 0:
        r = m.predict(f, classes=[0], conf=0.35, retina_masks=True, verbose=False, imgsz=960)[0]
        best = None
        if r.masks is not None:
            for k in range(len(r.boxes)):
                x1, y1, x2, y2 = r.boxes.xyxy[k].tolist(); h = y2-y1
                cx = (x1+x2)/2; score = h - abs(cx-360)*0.5
                if best is None or score > best[0]: best = (score, k)
        if best:
            mk = (r.masks.data[best[1]].cpu().numpy() > 0.5).astype(np.uint8)*255
            out[i] = cv2.resize(mk, (360, 640), interpolation=cv2.INTER_AREA)
    i += 1
np.savez_compressed('v2/maskB.npz', idx=np.array(sorted(out)), m=np.stack([out[k] for k in sorted(out)]))
print(len(out), i)
