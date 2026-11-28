# Build corrected label copies and the training lists with yellow images shown three times
import zipfile, json, re, os, sys, pathlib, collections
S = pathlib.Path(sys.argv[1])
D = S / 'fix'
(WF, HF) = (0.78, 0.85)
sp = json.load(open('notes/round2-retrain/round2_split.json'))['episodes']
r1 = json.load(open('demo/carla_yolo26_demo_results/dataset_audit_and_split.json'))['split']['splits']
print({k: len(v) for (k, v) in r1.items()})
ep = {e: k for (k, v) in sp.items() for e in v}
man = {f['stem']: f for f in json.load(open(S / 'manifest.json'))['frames']}
for d in ('images', 'labels'):
    (D / d).mkdir(parents=True, exist_ok=True)

def clean(text, scale, r1_frame=False):
    out = []
    ch = 0
    for l in text.splitlines():
        f = l.split()
        if len(f) != 5:
            continue
        c = int(f[0])
        (x, y, w, h) = map(float, f[1:])
        if scale and c in (1, 2, 3) and ((w * 1280 * (h * 720)) ** 0.5 >= 15):
            (w, h) = (w * WF, h * HF)
            ch += 1
        (x1, y1, x2, y2) = (max(0, x - w / 2), max(0, y - h / 2), min(1, x + w / 2), min(1, y + h / 2))
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(f'{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}')
    return ('\n'.join(out) + '\n', ch)
L = collections.defaultdict(list)
n = collections.Counter()

def add(z, img, lab, stem, group, scale, classes=None):
    p = D / 'images' / f'{stem}.png'
    if not p.exists():
        p.write_bytes(z.read(img))
    (t, ch) = clean(z.read(lab).decode(), scale)
    n['changed'] += ch
    (D / 'labels' / f'{stem}.txt').write_text(t)
    L[group].append(str(p))
    if group == 'train' and any((l.startswith('2 ') for l in t.splitlines())):
        for k in (1, 2):
            s = f'{stem}__y{k}'
            q = D / 'images' / f'{s}.png'
            if not q.exists():
                os.link(p, q)
            (D / 'labels' / f'{s}.txt').write_text(t)
            L[group].append(str(q))
z = zipfile.ZipFile('sources/CARLAImages/round2_bundle.zip')
for (s, f) in man.items():
    g = ep[f['episode']]
    if g == 'test':
        continue
    add(z, f'round2/images/{s}.png', f'round2/labels/{s}.txt', s, {'train': 'train', 'val': 'r2_val'}[g], f['annotator'] == 'A')
z = zipfile.ZipFile('sources/CARLAImages/OneDrive_1_07-10-2026.zip')
for (g, o) in (('train', 'train'), ('val', 'r1_val')):
    for s in r1[g]:
        add(z, f'images/{s}.png', f'labels/{s}.txt', s, o, False)
for (g, v) in L.items():
    (D / f'{g}.txt').write_text('\n'.join(v) + '\n')
    print(g, len(v))
print(n)
names = json.load(open('notes/round2-retrain/round2_split.json'))['class_names']
for g in ('r2_val', 'r1_val'):
    (D / f'{g}.yaml').write_text(f'path: {D}\ntrain: train.txt\nval: {g}.txt\nnames:\n' + ''.join((f'  {i}: {c}\n' for (i, c) in enumerate(names))))
