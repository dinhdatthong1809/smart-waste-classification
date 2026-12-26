"""Smoke test all model files and both Grad-CAM implementations.
Usage: python tests/smoke_test.py [path-to-a-real-image]
Without an image, uses a generated RGB pattern to check plumbing only.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from predict import load_model,predict
from gradcam import gradcam
from train import CLASSES

root=Path(__file__).resolve().parents[1]/"results"
if len(sys.argv)>1:
    image=Image.open(sys.argv[1]).convert("RGB")
else:
    rng=np.random.default_rng(42)
    image=Image.fromarray(rng.integers(0,256,size=(128,160,3),dtype=np.uint8))
torch.set_num_threads(2)
for name in ("MobileNetV3","Custom_CNN","HOG_SVM","HOG_RF"):
    m=load_model(name,root)
    r=predict(image,name,m)
    assert r["class"] in CLASSES
    if r["scores"] is not None:
        assert abs(sum(r["scores"].values())-1)<1e-4
    if name in ("MobileNetV3","Custom_CNN"):
        cam=gradcam(image,name,m)
        assert cam["class"]==r["class"]
        assert np.isfinite(cam["heatmap"]).all()
    print(name, r["class"], "OK")
