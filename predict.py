"""Suy luận ảnh đơn từ các checkpoint do train.py tạo. Chỉ tải checkpoint đáng tin cậy."""
import argparse, json
from pathlib import Path
from PIL import Image
import torch
import joblib
from train import CLASSES, VI, SmallCNN, mobile_backbone, mobile_preprocess, features

def load_model(name, results=Path("results"),device="cpu"):
    results=Path(results); device=torch.device(device)
    if name in ("HOG_SVM","HOG_RF"):
        path = results/(name+".joblib")
        if not path.exists():
            raise FileNotFoundError(f"Thiếu checkpoint {path}. Chạy python train.py --cpu hoặc khôi phục từ ZIP đồ án.")
        return joblib.load(path)
    if name=="Custom_CNN":
        model=SmallCNN()
        ckpt=torch.load(results/(name+".pt"),map_location=device,weights_only=True)
        model.load_state_dict(ckpt["state_dict"]); return model.to(device).eval()
    if name=="MobileNetV3":
        # Backbone đã đóng băng trong huấn luyện; nếu không có cache cục bộ,
        # dùng chính trọng số ImageNet1K_V1 từ torchvision.
        backbone_path=results/"MobileNetV3_backbone.pt"
        body=mobile_backbone(device,pretrained=not backbone_path.exists())
        if backbone_path.exists():
            body.load_state_dict(torch.load(backbone_path,map_location=device,weights_only=True))
        ckpt=torch.load(results/"MobileNetV3.pt",map_location=device,weights_only=True)
        head=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(ckpt["params"]["embedding_dim"],len(CLASSES)))
        head.load_state_dict(ckpt["state_dict"]); return body.eval(),head.to(device).eval()
    raise ValueError(name)

def predict(img, name, model, device="cpu"):
    import numpy as np
    img=img.convert("RGB")
    if name.startswith("HOG_"):
        x=features(img)[None]; idx=int(model.predict(x)[0])
        # SVM RBF không dùng probability=True: không diễn giải decision score như xác suất.
        probs=model.predict_proba(x)[0] if name=="HOG_RF" else None
    else:
        with torch.no_grad():
            if name=="MobileNetV3":
                body,head=model; z=head(body(mobile_preprocess(img)[None].to(device)))
            else:
                a=np.asarray(img.resize((96,96)),dtype=np.float32)/255
                x=torch.from_numpy(a).permute(2,0,1)[None].to(device); z=model(x)
            probs=z.softmax(1).cpu().numpy()[0]; idx=int(probs.argmax())
    return {"class":CLASSES[idx],"label_vi":VI[idx],"scores":None if probs is None else {CLASSES[i]:float(p) for i,p in enumerate(probs)},"note":"Scores are not calibrated probabilities." if probs is not None else "SVM produces a label only."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("image",type=Path); p.add_argument("--results",type=Path,default=Path("results")); p.add_argument("--model",choices=["HOG_SVM","HOG_RF","Custom_CNN","MobileNetV3"])
    args=p.parse_args(); torch.set_num_threads(4)
    name=args.model or json.loads((args.results/"summary.json").read_text())["selected_by_val_macro_f1"]
    model=load_model(name,args.results)
    with Image.open(args.image) as img: print(json.dumps(predict(img,name,model),ensure_ascii=False,indent=2))
