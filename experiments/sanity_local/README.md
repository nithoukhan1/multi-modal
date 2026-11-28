# Local sanity check (NOT part of the protocol)

**Purpose:** catch bugs before spending Kaggle quota. Not used for any claim.
**Setup:** local GTX 1660 Ti (AMP disabled by Ultralytics on this GPU), 20 epochs instead of 200, seed 0, otherwise the B2 / M1 configs. Commit at run time: see `receipt.json`.

| Metric (validation, 128 images) | B2 flat | M1 MF-YOLO |
|---|---:|---:|
| mAP50 | 0.852 | 0.839 |
| mAP50-95 | 0.466 | 0.419 |
| fracture macro mAP50-95 | 0.443 | 0.388 |
| precision / recall | 0.794 / 0.806 | 0.870 / 0.753 |
| seconds per epoch | 29.0 | 32.1 |

Per class (AP50-95), M1 − B2: Comminuted −0.02, Greenstick −0.02, Linear −0.02, Oblique Displaced +0.01, Oblique +0.07, **Segmental −0.47**, Spiral −0.05, Transverse Displaced +0.02, Transverse −0.00. AP50 is higher for M1 in 6 of 9 fracture classes.

**Reading:**
1. The pipeline works end to end for both models (no NaN, losses fall, metrics rise).
2. Both models are still improving steeply at epoch 20 (M1 starts a little slower, as expected for a new randomly initialised head layer); 20 epochs says nothing about the 200-epoch result.
3. Almost the whole gap comes from **Segmental, which has only 3 validation boxes**; one box changes its AP by about 0.3. Linear has 1 validation box. A 9-class macro average therefore swings strongly with 2 classes that are barely measurable on validation.
