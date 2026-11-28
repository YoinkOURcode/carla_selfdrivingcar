# Compare labelled light boxes with model predictions per annotator to fit the scaling factors
import json, sys, zipfile, re, random, io, pathlib, numpy as np
from PIL import Image
from ultralytics import YOLO
S = pathlib.Path(sys.argv[1])
split = json.load(open('notes/round2-retrain/round2_split.json'))
tr = set(split['episodes']['train'])
fr = [f for f in json.load(open(S / 'manifest.json'))['frames'] if f['episode'] in tr]
z = zipfile.ZipFile('sources/CARLAImages/round2_bundle.zip')
random.seed(3001)
m = YOLO(S / 'ft1280.pt')
out = []
for ann in ('A', 'B'):
    L = [f for f in fr if f['annotator'] == ann]
    random.shuffle(L)
    n = 0
    R = []
    for f in L:
        gt = [l.split() for l in z.read(f"round2/labels/{f['stem']}.txt").decode().splitlines()]
        gt = [list(map(float, g)) for g in gt if len(g) == 5 and int(g[0]) in (1, 2, 3)]
        if not gt:
            continue
        n += 1
        if n > 400:
            break
        im = Image.open(io.BytesIO(z.read(f"round2/images/{f['stem']}.png"))).convert('RGB')
        r = m.predict(np.array(im)[:, :, ::-1], imgsz=1280, conf=0.25, device='mps', verbose=False, classes=[1, 2, 3])[0].boxes.xyxy.cpu().numpy()
        if not len(r):
            continue
        for g in gt:
            (x, y, w, h) = (g[1] * 1280, g[2] * 720, g[3] * 1280, g[4] * 720)
            a = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            lt = np.maximum(a[:2], r[:, :2])
            rb = np.minimum(a[2:], r[:, 2:])
            i = np.prod(np.clip(rb - lt, 0, None), 1)
            u = w * h + np.prod(r[:, 2:] - r[:, :2], 1) - i
            ou = i / u
            j = ou.argmax()
            if ou[j] >= 0.3:
                p = r[j]
                R.append(((p[2] - p[0]) / w, (p[3] - p[1]) / h, ((p[0] + p[2]) / 2 - x) / w, ((p[1] + p[3]) / 2 - y) / h, (w * h) ** 0.5, ou[j]))
    R = np.array(R)
    print(ann, 'pairs', len(R), 'pred/label w q25,50,75', np.percentile(R[:, 0], [25, 50, 75]).round(2), 'h', np.percentile(R[:, 1], [25, 50, 75]).round(2), 'dx', np.median(R[:, 2]).round(3), 'dy', np.median(R[:, 3]).round(3), 'median iou', np.median(R[:, 5]).round(2))
    for (lo, hi) in ((0, 15), (15, 30), (30, 500)):
        q = R[(R[:, 4] >= lo) & (R[:, 4] < hi)]
        print('  size', lo, hi, len(q), 'w', np.median(q[:, 0]).round(2), 'h', np.median(q[:, 1]).round(2), 'iou', np.median(q[:, 5]).round(2))
