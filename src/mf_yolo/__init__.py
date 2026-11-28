"""MF-YOLO: morphology-factorized detection head for HBFMID (research code)."""

__version__ = "0.1.0"

CLASS_NAMES = ['Comminuted', 'Greenstick', 'Healthy', 'Linear', 'Oblique Displaced', 'Oblique',
               'Segmental', 'Spiral', 'Transverse Displaced', 'Transverse']
HEALTHY_ID = 2
FRACTURE_IDS = [i for i in range(10) if i != HEALTHY_ID]
