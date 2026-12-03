import sys, glob, os, numpy as np, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from PIL import Image
w, root = sys.argv[1], sys.argv[2]
m = YOLO(w)
imgs = sorted(glob.glob(os.path.join(root, "valid", "images", "*")))
rows = []
for f in imgs:
    lf = os.path.join(root, "valid", "labels", os.path.splitext(os.path.basename(f))[0] + ".txt")
    if not os.path.exists(lf): continue
    L = np.loadtxt(lf, ndmin=2)
    if not len(L): continue
    W, H = Image.open(f).size
    g = torch.tensor(L[:, 1:5]) * torch.tensor([W, H, W, H])
    gx = torch.cat([g[:, :2] - g[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2], 1)
    r = m.predict(f, conf=0.25, iou=0.7, device=0, verbose=False)[0]
    pb, pc = r.boxes.xyxy.cpu().double(), r.boxes.cls.cpu()
    for i in range(len(L)):
        same = pc == int(L[i, 0])
        best_any = float(box_iou(gx[i:i+1], pb).max()) if len(pb) else 0.0
        best = float(box_iou(gx[i:i+1], pb[same]).max()) if same.any() else 0.0
        rows.append((int(L[i, 0]), float(g[i, 2]), float(g[i, 3]), W, H, best, best_any))
a = np.array(rows)
print("GT boxes", len(a), "image sizes", sorted(set(zip(a[:,3].astype(int), a[:,4].astype(int))))[:5])
side = np.sqrt(a[:,1]*a[:,2]); print("box side px: median %.0f, 10%% %.0f, 90%% %.0f" % tuple(np.percentile(side,[50,10,90])))
for nm, col in (("same-class", 5), ("any-class", 6)):
    v = a[:, col]; det = v[v >= 0.5]
    print(nm, "found(IoU>=.5) %.2f | among found: median IoU %.3f, IoU>=.75 %.2f, >=.85 %.2f" % ((v>=.5).mean(), np.median(det), (det>=.75).mean(), (det>=.85).mean()))
frac = a[:,0] != 2
v = a[frac,6]; det=v[v>=.5]; print("fracture GT", frac.sum(), "median IoU %.3f, >=.75 %.2f" % (np.median(det), (det>=.75).mean()))
small = side[frac] < np.median(side[frac])
for nm, mk in (("smaller half", small), ("larger half", ~small)):
    vv = a[frac,6][mk]; d=vv[vv>=.5]; print(" ", nm, "median IoU %.3f, >=.75 %.2f" % (np.median(d), (d>=.75).mean()))
