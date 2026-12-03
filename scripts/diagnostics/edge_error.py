import sys, glob, os, numpy as np, torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
w, root = sys.argv[1], sys.argv[2]; m = YOLO(w); E = []
for f in sorted(glob.glob(os.path.join(root, "valid", "images", "*"))):
    lf = os.path.join(root, "valid", "labels", os.path.splitext(os.path.basename(f))[0] + ".txt")
    if not os.path.exists(lf): continue
    L = np.loadtxt(lf, ndmin=2)
    if not len(L): continue
    g = torch.tensor(L[:, 1:5]) * 640; gx = torch.cat([g[:, :2] - g[:, 2:] / 2, g[:, :2] + g[:, 2:] / 2], 1)
    pb = m.predict(f, conf=0.25, iou=0.7, device=0, verbose=False)[0].boxes.xyxy.cpu().double()
    if not len(pb): continue
    iou = box_iou(gx, pb)
    for i in range(len(gx)):
        j = int(iou[i].argmax())
        if iou[i, j] >= 0.5 and L[i, 0] != 2:
            d = (pb[j] - gx[i]).numpy(); E.append(list(d) + [float(g[i, 2]), float(g[i, 3]), float(iou[i, j])])
E = np.array(E); d = E[:, :4]
print("matched fracture boxes", len(E))
print("signed edge error px (x1,y1,x2,y2) mean", np.round(d.mean(0), 1), " median abs", np.round(np.median(np.abs(d), 0), 1))
print("width ratio pred/gt median %.3f, height ratio %.3f" % (np.median((d[:,2]-d[:,0]+E[:,4])/E[:,4]), np.median((d[:,3]-d[:,1]+E[:,5])/E[:,5])))
print("abs edge error / box side: median %.3f" % np.median(np.abs(d) / np.sqrt(E[:,4]*E[:,5])[:, None]))
