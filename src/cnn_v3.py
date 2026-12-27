import numpy as np
from PIL import Image
from scipy import ndimage as ndi

def ink_mask(im):
    a = ndi.median_filter(np.asarray(im.convert("L"), np.float32), 3)
    # flat-field: background = closing (removes dark strokes, keeps shadow edges)
    bg = ndi.uniform_filter(ndi.grey_closing(a, size=(21,21)), 5)
    d = np.clip((bg - a) / np.maximum(bg, 1), 0, 1)
    d = ndi.gaussian_filter(d, 0.7)
    hi = np.percentile(d, 99.5)
    m = d > max(0.12, 0.4*hi)
    lab, n = ndi.label(m, structure=np.ones((3,3)))
    if n:
        sizes = ndi.sum(m, lab, np.arange(1,n+1))
        m = np.isin(lab, np.arange(1,n+1)[sizes >= max(8, 0.02*sizes.max())])
    return m, d

def deskew(im):
    a = im.convert("L")
    fill = int(np.median(np.asarray(a)))
    m, _ = ink_mask(a)
    mi = Image.fromarray((m*255).astype(np.uint8))
    def height(t):
        r = np.asarray(mi.rotate(t, Image.BILINEAR)).sum(1).astype(float)
        return (r**2).sum()
    best = max(np.arange(-9,9.5,0.5), key=height)
    if height(best) < 1.03*height(0): best = 0
    return a.rotate(best, Image.BILINEAR, fillcolor=fill) if best else a

def glyphs(im):
    """Return a list of 64x64 float arrays (ink=bright), left to right."""
    im = deskew(im)
    m, d = ink_mask(im)
    rows = m.sum(1) > 0
    lab, n = ndi.label(rows)
    if n == 0: return []
    k = 1 + int(np.argmax(ndi.sum(m.sum(1), lab, np.arange(1,n+1))))
    ys = np.where(lab == k)[0]; y0, y1 = ys[0], ys[-1]+1
    h = y1 - y0
    cols = m[y0:y1].sum(0) > 0
    lab, n = ndi.label(cols)
    runs = []
    for i in range(1, n+1):
        xs = np.where(lab == i)[0]; x0, x1 = xs[0], xs[-1]+1
        if x1-x0 < 0.12*h: continue
        parts = max(1, int(round((x1-x0)/(0.62*h)))) if x1-x0 > 0.85*h else 1
        e = np.linspace(x0, x1, parts+1).astype(int)
        runs += list(zip(e[:-1], e[1:]))
    out = []
    scale = d[m].mean() if m.any() else 1
    for x0, x1 in runs:
        c = np.clip(d[y0:y1, x0:x1] / (scale + 1e-5), 0, 1.5) / 1.5
        s = 56 / max(h, x1-x0)
        c = Image.fromarray((c*255).astype(np.uint8)).resize((max(1,int((x1-x0)*s)), max(1,int(h*s))), Image.BILINEAR)
        box = Image.new("L", (64,64), 0); box.paste(c, ((64-c.width)//2, (64-c.height)//2))
        out.append(np.asarray(box, np.float32)/255)
    return out

# ---- CNN v3: cut out each glyph, then classify (tens head + units head) ----
import random, time, torch, torch.nn as nn
from torch.utils.data import DataLoader

class Canvases(torch.utils.data.Dataset):
    def __len__(self): return 9000
    def __getitem__(self, i):
        rng = random.Random(1000+i)
        lab = toGole(random_number(rng, 4, 20)); im = render(lab, rng)
        if rng.random() < 0.7: im = damage(im, rng)
        g, p = glyphs(im), golePairs(lab)
        return [(x, int(t)) for x, t in zip(g, p)] if len(g) == len(p) else []

t0 = time.time()
data = [c for l in DataLoader(Canvases(), batch_size=None, num_workers=4, collate_fn=lambda x: x) for c in l]
X = torch.from_numpy(np.stack([d[0] for d in data]))[:,None]; y = torch.tensor([d[1] for d in data])
print("glyph crops:", len(y), "minutes:", (time.time()-t0)/60)

def blk(i,o): return [nn.Conv2d(i,o,3,1,1,bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
torch.manual_seed(SEED)
cnn = nn.Sequential(*blk(1,32), *blk(32,64), *blk(64,128), *blk(128,128), nn.Flatten(),
                    nn.Linear(128*16,256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256,20)).cuda()

@torch.no_grad()
def classify(x):
    o = cnn(x.cuda()); return (o[:,:10].argmax(1)*10 + o[:,10:].argmax(1)).cpu()

def cnn_predict(p):
    g = glyphs(Image.open(p))
    if not g: return ""
    return "".join(f"{v:02d}" for v in classify(torch.from_numpy(np.stack(g))[:,None]).tolist())

val = meta[meta.split=="validation"]
E, BS = 12, 256
tr = len(y) - 3000
opt = torch.optim.AdamW(cnn.parameters(), 1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=E*(tr//BS))
best = -1
for ep in range(E):
    cnn.train(); perm = torch.randperm(tr)
    for s in range(tr//BS):
        b = perm[s*BS:(s+1)*BS]; o = cnn(X[b].cuda()); t = y[b].cuda()
        loss = nn.functional.cross_entropy(o[:,:10], t//10) + nn.functional.cross_entropy(o[:,10:], t%10)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    cnn.eval()
    glyph_acc = float((classify(X[tr:]) == y[tr:]).float().mean())
    v = float(np.mean([parse(cnn_predict(p)) == parse(l) for p, l in zip(val.path, val.label)]))
    if v >= best: best = v; torch.save(cnn.state_dict(), "cnn.pt")
    print(ep, "glyph", round(glyph_acc,3), "val", round(v,3))
print("CNN train minutes:", (time.time()-t0)/60, "params:", sum(p.numel() for p in cnn.parameters()))
cnn.load_state_dict(torch.load("cnn.pt")); cnn.eval()
evaluate("CNN", "v3", cnn_predict)
