"""Grad-CAM for the two convolutional models used by this project.

Compute gradients against the same preprocessed input used for inference. No
forward hooks or parameter-gradient mutation: safe for cached shared models.
"""
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from train import mobile_preprocess, CLASSES


def gradcam(image, name, model, target=None):
    """Return aligned model-view image, colored overlay, heatmap and class.

    The model view for MobileNet is its actual 224x224 center crop, not a
    stretched heatmap over the original photograph.
    """
    image = image.convert("RGB")
    with torch.enable_grad():
        if name == "MobileNetV3":
            body, head = model
            device = next(body.parameters()).device
            x = mobile_preprocess(image).unsqueeze(0).to(device).requires_grad_(True)
            activations = body[0](x)
            logits = head(body[2](body[1](activations)))
            mean = torch.tensor([.485,.456,.406], device=device).view(3,1,1)
            std = torch.tensor([.229,.224,.225], device=device).view(3,1,1)
            rgb = (x[0].detach()*std+mean).clamp(0,1)
        elif name == "Custom_CNN":
            device = next(model.parameters()).device
            array = np.asarray(image.resize((96,96)), dtype=np.float32)/255
            x = torch.from_numpy(array).permute(2,0,1).unsqueeze(0).to(device).requires_grad_(True)
            activations = model.features[:-1](x)
            logits = model.classifier(model.features[-1](activations))
            rgb = x[0].detach()
        else:
            raise ValueError("Grad-CAM chỉ hỗ trợ hai mô hình CNN.")
        target = int(logits.argmax(dim=1).item()) if target is None else int(target)
        if not 0 <= target < len(CLASSES):
            raise ValueError("Invalid target")
        grads = torch.autograd.grad(logits[0,target], activations)[0]
        weights = grads.mean(dim=(2,3),keepdim=True)
        cam = (weights*activations).sum(dim=1,keepdim=True).relu()
        cam = F.interpolate(cam, size=rgb.shape[-2:], mode="bilinear", align_corners=False)[0,0]
        span = float((cam.max()-cam.min()).detach())
        informative = span > 1e-8
        cam = ((cam-cam.min())/max(span,1e-8)).detach().cpu().numpy()
        base = rgb.permute(1,2,0).cpu().numpy()
        colored = colormaps["turbo"](cam)[...,:3]
        # Grad-CAM is relative saliency; low response leaves original intact.
        alpha = (.60*cam)[...,None]
        overlay = np.clip(base*(1-alpha)+colored*alpha,0,1)
    to_img=lambda a: Image.fromarray(np.uint8(np.clip(a,0,1)*255))
    return {"input":to_img(base),"overlay":to_img(overlay),"heatmap":cam,
            "class":CLASSES[target],"informative":informative}
