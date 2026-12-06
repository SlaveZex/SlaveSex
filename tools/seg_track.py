import numpy as np, cv2, pickle
from ultralytics import YOLO
m = YOLO('yolo11s-seg.pt')
cap = cv2.VideoCapture('src60.mp4'); i = 0; out = {}
while True:
    ok, fr = cap.read()
    if not ok: break
    if i % 2 == 0:
        r = m.track(fr, classes=[0, 2, 7], persist=True, retina_masks=True, conf=0.25, imgsz=960, verbose=False, tracker='bytetrack.yaml')[0]
        items = []
        if r.masks is not None:
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1]*len(r.boxes)
            for mk, c, b, tid, cf in zip(r.masks.data.cpu().numpy(), r.boxes.cls.int().tolist(), r.boxes.xyxy.tolist(), ids, r.boxes.conf.tolist()):
                small = cv2.resize((mk*255).astype(np.uint8), (360, 640), interpolation=cv2.INTER_AREA)
                items.append(dict(cls=c, box=b, id=tid, conf=cf, mask=small))
        out[i] = items
        if i % 40 == 0: print(i, len(items), flush=True)
    i += 1
pickle.dump(out, open('seg/track.pkl', 'wb'))
print('done', i)
