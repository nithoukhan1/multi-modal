"""Diagnostic: edge-wise uncertainty voting. Each edge of a kept box = weighted mean of that edge over overlapping raw
predictions of the same class, weight = score * exp(-(1-IoU)^2/st) / variance of that edge's DFL distribution.
Usage: vote2.py weights data.yaml st mode(none|box|edge)"""
import sys, torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou
from ultralytics.utils import ops

ST = float(sys.argv[3]); MODE = sys.argv[4]
m = YOLO(sys.argv[1]); DET = m.model.model[-1]

class V(DetectionValidator):
    def postprocess(self, preds):
        out = super().postprocess(preds)
        if MODE == "none":
            return out
        y, x = preds
        B, _, A = x["boxes"].shape
        p = x["boxes"].float().view(B, 4, DET.reg_max, A).softmax(2)
        bins = torch.arange(DET.reg_max, device=p.device, dtype=p.dtype).view(1, 1, -1, 1)
        mu = (p * bins).sum(2); var = (p * bins ** 2).sum(2) - mu ** 2          # (B,4,A) in stride units
        st_ = DET.strides.to(p.device).view(1, 1, -1).float(); assert st_.shape[-1] == A, (st_.shape, A)
        var = var * st_ ** 2 + 1.0               # pixels^2, +1 px^2 floor
        for b, o in enumerate(out):
            if not len(o["bboxes"]):
                continue
            raw = y[b].T.float(); rb = ops.xywh2xyxy(raw[:, :4]); rs = raw[:, 4:]
            iou = box_iou(o["bboxes"].float(), rb)
            sc = rs[:, o["cls"].long()].T
            base = sc * torch.exp(-(1 - iou) ** 2 / ST) * (iou > 0.5) * (sc > 0.01)  # (K,A)
            if MODE == "box":
                w = base.unsqueeze(-1).expand(-1, -1, 4)
            else:
                w = base.unsqueeze(-1) / var[b].T.unsqueeze(0)                     # (K,A,4)
            new = (w * rb.unsqueeze(0)).sum(1) / w.sum(1).clamp_min(1e-12)
            keep = base.sum(1) > 0
            o["bboxes"][keep] = new[keep].to(o["bboxes"].dtype)
        return out

r = m.val(data=sys.argv[2], device=0, plots=False, verbose=False, workers=0, batch=8, validator=V)
ap = r.box.all_ap.mean(0)
print("RESULT %-5s st=%.3f %s mAP50 %.4f mAP50-95 %.4f AP75 %.4f AP85 %.4f" % (MODE, ST, sys.argv[1].split("/")[-1], r.box.map50, r.box.map, ap[5], ap[7]), flush=True)
