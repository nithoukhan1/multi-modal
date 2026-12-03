import sys, numpy as np
from ultralytics import YOLO
w, data = sys.argv[1], sys.argv[2]
r = YOLO(w).val(data=data, device=0, plots=False, verbose=False, workers=0, batch=8)
ap = r.box.all_ap  # (nc, 10) at IoU .50:.05:.95
names = r.names; idx = r.box.ap_class_index
print("IoU thr  ", " ".join("%.2f" % t for t in np.linspace(.5, .95, 10)))
print("mean AP  ", " ".join("%.3f" % v for v in ap.mean(0)))
for i, c in enumerate(idx):
    print("%-22s" % names[int(c)], " ".join("%.2f" % v for v in ap[i]))
