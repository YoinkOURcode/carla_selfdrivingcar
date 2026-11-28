# Score the earlier and retrained models on original and corrected validation labels
import json, sys, pathlib, collections, numpy as np
from ultralytics import YOLO
S = pathlib.Path(sys.argv[1])
D = S / 'fix'
man = {f['stem']: f for f in json.load(open(S / 'manifest.json'))['frames']}
M = {'current': S / 'ft1280.pt', 'retrained': S / 'fixrun/weights/best.pt'}

def preds(tag, mp, y, name):
    d = S / 'cmp' / f'{tag}_{name}'
    if not (d / 'predictions.json').exists():
        YOLO(mp).val(data=y, split='val', imgsz=1280, batch=4, device='mps', conf=0.001, save_json=True, plots=False, project=str(S / 'cmp'), name=f'{tag}_{name}', exist_ok=True, workers=0, verbose=False)
    P = collections.defaultdict(lambda : [[], [], []])
    for p in json.load(open(d / 'predictions.json')):
        (x, yy, w, h) = p['bbox']
        q = P[str(p['image_id'])]
        q[0].append((x, yy, x + w, yy + h))
        q[1].append(p['score'])
        q[2].append(p['category_id'] - 1)
    return {k: (np.array(v[0]), np.array(v[1]), np.array(v[2])) for (k, v) in P.items()}

def gt(path, W=1280, H=720):
    (b, c) = ([], [])
    for l in path.read_text().splitlines():
        f = l.split()
        if len(f) != 5:
            continue
        (k, x, y, w, h) = (int(f[0]), *map(float, f[1:]))
        (x1, y1, x2, y2) = (max(0, x - w / 2), max(0, y - h / 2), min(1, x + w / 2), min(1, y + h / 2))
        if x2 > x1 and y2 > y1:
            b.append((x1 * W, y1 * H, x2 * W, y2 * H))
            c.append(k)
    return (np.array(b).reshape(-1, 4), np.array(c, int))

def iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.prod(np.clip(rb - lt, 0, None), 2)
    ar = lambda q: np.prod(q[:, 2:] - q[:, :2], 1)
    return i / (ar(a)[:, None] + ar(b)[None] - i)

def table(P, G, c):
    T = {}
    for (st, (b, k)) in G.items():
        tb = b[k == c]
        (pb, ps, pc) = P.get(st, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        m = pc == c
        (pb, ps) = (pb[m], ps[m])
        o = np.argsort(-ps)
        (pb, ps) = (pb[o], ps[o])
        ov = iou(pb, tb)
        u = set()
        h = np.zeros(len(pb), bool)
        for i in range(len(pb)):
            if len(tb) and ov[i].max() >= 0.5:
                j = int(ov[i].argmax())
                if j not in u:
                    u.add(j)
                    h[i] = 1
        T[st] = (ps, h, len(tb))
    return T

def ap(T, st=None):
    R = [T[s] for s in (st if st is not None else T)]
    t = sum((r[2] for r in R))
    if not t:
        return None
    s = np.concatenate([r[0] for r in R])
    h = np.concatenate([r[1] for r in R])
    if not len(s):
        return 0.0
    o = np.argsort(-s)
    tp = np.cumsum(h[o])
    r = tp / t
    p = tp / np.arange(1, len(o) + 1)
    r = np.r_[0, r, r[-1], 1]
    p = np.r_[1, p, 0, 0]
    e = np.flip(np.maximum.accumulate(np.flip(p)))
    g = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(g, r, e), g))
stems = [p.stem for p in sorted((S / 'data/labels/val').glob('*.txt'))]
G = {'corrected': {s: gt(D / f'labels/{s}.txt') for s in stems}, 'original': {s: gt(S / f'data/labels/val/{s}.txt') for s in stems}}
sets = {'all': stems, 'B': [s for s in stems if man[s]['annotator'] == 'B'], 'A': [s for s in stems if man[s]['annotator'] == 'A']}
N = ['veh', 'red', 'yel', 'grn', 'adult', 'child', 'speed']
out = {}
PR = {t: preds(t, str(m), str(S / 'data.yaml'), 'r2') for (t, m) in M.items()}
for (lab, g) in G.items():
    for t in M:
        TT = [table(PR[t], g, c) for c in range(7)]
        for (sn, st) in sets.items():
            v = [ap(x, st) for x in TT]
            out[f'{lab}|{t}|{sn}'] = v
            print(f'{lab:9s} {t:9s} {sn:6s} ' + ' '.join((f'{n}={x:.3f}' for (n, x) in zip(N, v))), f'mean={np.mean(v):.3f}')
(A, B) = [table(PR[t], G['corrected'], 2) for t in M]
ep = collections.defaultdict(list)
for s in stems:
    ep[man[s]['episode']].append(s)
rng = np.random.default_rng(3001)
E = list(ep)
d = []
for _ in range(2000):
    st = [s for e in rng.choice(E, len(E)) for s in ep[e]]
    (a, b) = (ap(A, st), ap(B, st))
    if a is not None and b is not None:
        d.append(b - a)
print('yellow change corrected', ap(B) - ap(A), 'bootstrap 95%', np.percentile(d, [2.5, 97.5]).round(3), 'episodes with yellow', sum((any((A[s][2] for s in ep[e])) for e in E)))
r1 = [p.strip().split('/')[-1][:-4] for p in open(D / 'r1_val.txt')]
from PIL import Image
(W, H) = Image.open(D / f'images/{r1[0]}.png').size
Gr = {s: gt(D / f'labels/{s}.txt', W, H) for s in r1}
for (t, m) in M.items():
    P = preds(t, str(m), str(D / 'r1_val.yaml'), 'r1')
    v = [ap(table(P, Gr, c)) for c in range(4)]
    print('r1_val', t, ' '.join((f'{n}={x:.3f}' for (n, x) in zip(N, v))), f'mean={np.mean(v):.3f}')
for t in M:
    n = sum(((PR[t][s][1] >= 0.25).sum() if s in PR[t] else 0 for s in stems))
    print(t, 'conf>=.25 boxes', n)
    for (c, nm) in ((1, 'red'), (2, 'yel'), (3, 'grn')):
        hit = tot = 0
        for s in stems:
            (b, k) = G['corrected'][s]
            tb = b[k == c]
            tot += len(tb)
            if s in PR[t] and len(tb):
                (pb, ps, pc) = PR[t][s]
                pb = pb[(ps >= 0.25) & (pc == c)]
                if len(pb):
                    hit += (iou(tb, pb).max(1) >= 0.5).sum()
        print(' ', nm, 'found at conf .25', round(hit / tot, 3), tot)
