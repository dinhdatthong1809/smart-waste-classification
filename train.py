"""Đồ án phân loại rác thải TrashNet. Chạy: python train.py --data data/dataset-resized --out results
Mọi lựa chọn mô hình dựa trên validation macro-F1; test chỉ dùng để báo cáo cuối."""
import argparse, copy, hashlib, json, os, random, time, urllib.request, zipfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageEnhance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from skimage.feature import hog
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms, models

CLASSES = ["cardboard","glass","metal","paper","plastic","trash"]
VI = ["Carton","Thủy tinh","Kim loại","Giấy","Nhựa","Rác khác"]
URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
N = len(CLASSES)
SEED = 42

def seed_all(seed=SEED):
    """Cố định seed cho random, numpy và torch để thí nghiệm có thể tái lập."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def download(data):
    """Tải và giải nén bộ dữ liệu TrashNet chính thức nếu chưa có sẵn trên máy."""
    if data.is_dir() and all((data/c).is_dir() for c in CLASSES): return
    data.parent.mkdir(parents=True, exist_ok=True)
    z=data.parent/"dataset-resized.zip"
    print("Downloading official TrashNet archive...",flush=True)
    urllib.request.urlretrieve(URL,z)
    # Chỉ cho phép các đường dẫn thuộc thư mục đích (chống zip traversal).
    with zipfile.ZipFile(z) as archive:
        for info in archive.infolist():
            if not (data.parent/info.filename).resolve().is_relative_to(data.parent.resolve()):
                raise ValueError("Unsafe zip path")
        archive.extractall(data.parent)
    if not data.exists(): raise FileNotFoundError(data)

def scan(data):
    """Kiểm tra ảnh hỏng, kích thước, trùng lặp nội dung RGB; không dùng tệp metadata."""
    rows=[]; raw=Counter(); bad=[]; duplicates=[]; conflicts=[]
    for label,c in enumerate(CLASSES):
        for p in sorted((data/c).glob("*")):
            if p.suffix.lower() not in {".jpg",".jpeg",".png"}: continue
            raw[c]+=1
            try:
                with Image.open(p) as img:
                    rgb=img.convert("RGB"); a=np.asarray(rgb)
                    h=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
                    w,ht=rgb.size; brightness=float(a.mean())
                rows.append(dict(file=str(p.relative_to(data)),label=label,category=c,width=w,height=ht,brightness=brightness,sha256=h))
            except Exception as e: bad.append({"file":str(p.relative_to(data)),"error":str(e)})
    df=pd.DataFrame(rows)
    # Một nội dung xuất hiện ở nhiều lớp: bỏ tất cả bản sao vì nhãn mâu thuẫn.
    kept=[]
    for h,g in df.groupby("sha256",sort=False):
        if g.category.nunique()>1:
            conflicts.append(g.file.tolist())
        else:
            kept.append(g.iloc[0])
            duplicates.extend(g.file.iloc[1:].tolist())
    df=pd.DataFrame(kept).reset_index(drop=True)
    return df, dict(raw_counts=dict(raw),bad=bad,duplicates=duplicates,conflicts=conflicts)

def split(df):
    """70/15/15 stratified; tách trước preprocessing và augmentation."""
    train,hold=train_test_split(df,test_size=.30,random_state=SEED,stratify=df.label)
    val,test=train_test_split(hold,test_size=.50,random_state=SEED,stratify=hold.label)
    splits=[]
    for name,d in [("train",train),("val",val),("test",test)]:
        s=d.copy(); s["split"]=name; splits.append(s)
    manifest=pd.concat(splits,ignore_index=True)
    assert manifest.sha256.is_unique and len(manifest)==len(df)
    return manifest

def read_image(path):
    """Mở ảnh từ đường dẫn và chuyển về RGB."""
    with Image.open(path) as im: return im.convert("RGB")
def image_for(row,data):
    """Đọc ảnh RGB tương ứng với một dòng manifest (ghép thư mục gốc với đường dẫn tương đối)."""
    return read_image(data/row.file)
def save_fig(out,name):
    """Căn chỉnh bố cục, lưu biểu đồ matplotlib ra file PNG rồi đóng figure để giải phóng bộ nhớ."""
    plt.tight_layout(); plt.savefig(out/name,dpi=180,bbox_inches="tight"); plt.close()

def eda(manifest,data,out):
    """Phân tích khám phá dữ liệu: vẽ phân bố lớp theo split, ảnh mẫu và histogram độ sáng."""
    counts=pd.crosstab(manifest.category,manifest.split).reindex(CLASSES).reindex(columns=["train","val","test"])
    counts["total"]=counts.sum(axis=1); counts.to_csv(out/"split_counts.csv")
    fig,ax=plt.subplots(figsize=(8,4))
    counts[["train","val","test"]].plot.bar(stacked=True,ax=ax,color=["#146c80","#78a999","#e6a33e"])
    ax.set_ylabel("Images"); ax.set_xlabel(""); ax.set_xticklabels(CLASSES,rotation=20); ax.legend(loc="upper right")
    for i,total in enumerate(counts.total): ax.text(i,total+6,str(total),ha="center",fontsize=9)
    ax.set_ylim(0,counts.total.max()*1.15); save_fig(out,"class_distribution.png")
    fig,axs=plt.subplots(2,6,figsize=(11,4))
    for i,c in enumerate(CLASSES):
        sample=manifest[manifest.category==c].sample(2,random_state=SEED)
        for j,(_,r) in enumerate(sample.iterrows()):
            axs[j,i].imshow(image_for(r,data)); axs[j,i].axis("off")
            if j==0: axs[j,i].set_title(c)
    save_fig(out,"sample_images.png")
    fig,ax=plt.subplots(figsize=(8,4))
    for c in CLASSES:
        ax.hist(manifest.loc[manifest.category==c,"brightness"],bins=18,alpha=.45,label=c)
    ax.set(xlabel="Mean RGB intensity (0–255)",ylabel="Images"); ax.legend(ncol=3,fontsize=8)
    save_fig(out,"brightness.png")

def features(img):
    """HOG mô tả cạnh/hướng; thêm histogram RGB để không mất thông tin màu."""
    a=np.asarray(img.resize((96,96)),dtype=np.float32)/255
    gray=a@np.array([.299,.587,.114],dtype=np.float32)
    v=hog(gray,orientations=9,pixels_per_cell=(12,12),cells_per_block=(2,2),block_norm="L2-Hys")
    hist=np.concatenate([np.histogram(a[:,:,k],bins=16,range=(0,1))[0]/(96*96) for k in range(3)])
    return np.concatenate([v,hist]).astype(np.float32)
def metrics(y,p):
    """Tính accuracy, precision, recall và macro-F1 từ nhãn thật y và nhãn dự đoán p."""
    pr,re,f1,_=precision_recall_fscore_support(y,p,labels=list(range(N)),average="macro",zero_division=0)
    return {"accuracy":float(accuracy_score(y,p)),"precision_macro":float(pr),"recall_macro":float(re),"f1_macro":float(f1)}
def record_model(name,preds,ys,params,tr_time,outputs,out):
    """Ghi lại metrics cho cả ba split, lưu confusion matrix và báo cáo theo lớp của một mô hình ra file CSV."""
    m={"model":name,"params":params,"training_seconds":tr_time}
    for s in ["train","val","test"]: m[s]=metrics(ys[s],preds[s])
    outputs[name]=m
    cm=confusion_matrix(ys["test"],preds["test"],labels=range(N))
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/(name+"_confusion.csv"))
    report=classification_report(ys["test"],preds["test"],labels=range(N),target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/(name+"_class_metrics.csv"))
    return m
def train_classical(ds,ys,data,out,outputs,predictions):
    """Trích đặc trưng HOG + RGB rồi huấn luyện SVM và Random Forest, chọn siêu tham số tốt nhất theo validation F1."""
    print("Extracting HOG + RGB features",flush=True)
    xs={s:np.stack([features(image_for(r,data)) for r in ds[s].itertuples()]) for s in ds}
    for name,grid in [
        ("HOG_SVM",[(f"C={c}",make_pipeline(StandardScaler(),SVC(C=c,kernel="rbf",gamma="scale",class_weight="balanced"))) for c in [1,10]]),
        ("HOG_RF",[(f"n_estimators={n}, max_features=sqrt",RandomForestClassifier(n_estimators=n,max_features="sqrt",class_weight="balanced",random_state=SEED,n_jobs=4)) for n in [100,250]])]:
        start=time.perf_counter(); candidates=[]
        for desc,model in grid:
            model.fit(xs["train"],ys["train"])
            score=metrics(ys["val"],model.predict(xs["val"]))["f1_macro"]
            candidates.append((score,desc,model)); print(name,desc,round(score,4),flush=True)
        _,desc,model=max(candidates,key=lambda x:x[0])
        pred={s:model.predict(xs[s]) for s in ds}; predictions[name]=pred
        record_model(name,pred,ys,desc,time.perf_counter()-start,outputs,out)
        joblib.dump(model,out/(name+".joblib"))
    return xs

class SmallCNN(nn.Module):
    """Mạng nhỏ; mỗi khối Conv-BN-ReLU-MaxPool. GAP + linear, giảm số tham số."""
    def __init__(self):
        super().__init__()
        layers=[]; cin=3
        for cout in [16,32,64,96]:
            layers += [nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(),nn.MaxPool2d(2)]
            cin=cout
        self.features=nn.Sequential(*layers)
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Dropout(.25),nn.Linear(96*4,N))
    def forward(self,x): return self.classifier(self.features(x))

def tensors(ds,data,size):
    """Resize ảnh về kích thước vuông và chuyển thành tensor NCHW chuẩn hóa [0,1] cho CNN."""
    arr=np.stack([np.asarray(image_for(r,data).resize((size,size)),dtype=np.uint8) for r in ds.itertuples()])
    return torch.from_numpy(arr).permute(0,3,1,2).float()/255.0
def loader(x,y,batch=64,shuffle=False):
    """Tạo DataLoader từ tensor ảnh và nhãn để duyệt dữ liệu theo batch."""
    return DataLoader(TensorDataset(x,torch.tensor(y,dtype=torch.long)),batch_size=batch,shuffle=shuffle,num_workers=0)
def augment(x):
    """Tăng cường dữ liệu chỉ cho tập train: lật ngang và thay đổi độ sáng nhẹ, không làm đổi nhãn."""
    mask=torch.rand(len(x),device=x.device)<.5
    x=x.clone(); x[mask]=x[mask].flip(-1)
    gain=torch.empty((len(x),1,1,1),device=x.device).uniform_(.85,1.15)
    return (x*gain).clamp(0,1)
@torch.no_grad()
def evaluate(model,dl,device,criterion):
    """Chạy mô hình ở chế độ eval trên một DataLoader, trả về mảng dự đoán và loss trung bình."""
    model.eval(); pred=[]; total=0
    for x,y in dl:
        x,y=x.to(device),y.to(device); z=model(x)
        total+=float(criterion(z,y))*len(y)
        pred.extend(z.argmax(1).cpu().numpy().tolist())
    return np.array(pred),total/len(dl.dataset)
def fit_deep(name,model,x,ys,device,criterion,epochs,lr,patience,apply_aug,out,outputs,predictions,params,start=None):
    """Huấn luyện mô hình deep learning với early stopping theo validation macro-F1, lưu trọng số và lịch sử tốt nhất."""
    seed_all(); dl={s:loader(x[s],ys[s],64,shuffle=False) for s in x}
    train_dl=loader(x["train"],ys["train"],64,shuffle=True)
    model.to(device); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    best=-1; state=None; best_ep=0; history=[]
    start=time.perf_counter() if start is None else start
    for ep in range(1,epochs+1):
        model.train(); loss=0; seen=0; trpred=[]; trtrue=[]
        for xb,yb in train_dl:
            xb,yb=xb.to(device),yb.to(device)
            if apply_aug: xb=augment(xb)
            opt.zero_grad(); z=model(xb); l=criterion(z,yb); l.backward(); opt.step()
            loss+=float(l.detach())*len(yb); seen+=len(yb)
            trpred.extend(z.argmax(1).detach().cpu().tolist()); trtrue.extend(yb.cpu().tolist())
        vp,vl=evaluate(model,dl["val"],device,criterion)
        vm=metrics(ys["val"],vp)
        tm=metrics(trtrue,trpred)
        history.append(dict(epoch=ep,train_loss=loss/seen,val_loss=vl,train_accuracy=tm["accuracy"],val_accuracy=vm["accuracy"],train_f1=tm["f1_macro"],val_f1=vm["f1_macro"]))
        print(name,ep,"train",round(tm["f1_macro"],4),"val",round(vm["f1_macro"],4),flush=True)
        if vm["f1_macro"]>best+1e-8:
            best=vm["f1_macro"]; state=copy.deepcopy(model.state_dict()); best_ep=ep
        elif ep-best_ep>=patience: break
    model.load_state_dict(state); model.eval()
    pred={s:evaluate(model,dl[s],device,criterion)[0] for s in dl}; predictions[name]=pred
    params.update(best_epoch=best_ep,epochs_run=len(history),lr=lr,patience=patience)
    record_model(name,pred,ys,params,time.perf_counter()-start,outputs,out)
    pd.DataFrame(history).to_csv(out/(name+"_history.csv"),index=False)
    torch.save({"state_dict":{k:v.cpu() for k,v in state.items()},"classes":CLASSES,"params":params},out/(name+".pt"))
    return model

def mobile_backbone(device, pretrained=True):
    """Dựng backbone MobileNetV3-Small từ trọng số ImageNet, đóng băng toàn bộ tham số để trích đặc trưng."""
    weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    net=models.mobilenet_v3_small(weights=weights)
    body=nn.Sequential(net.features,net.avgpool,nn.Flatten()).to(device).eval()
    for p in body.parameters(): p.requires_grad=False
    return body
def mobile_preprocess(img):
    """Tiền xử lý ảnh đúng chuẩn ImageNet (resize, center crop, normalize) như trọng số chính thức của torchvision."""
    return models.MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()(img)
@torch.no_grad()
def mobile_emb(ds,data,backbone,device):
    """Trích vector đặc trưng (embedding) của toàn bộ tập ảnh qua backbone MobileNet, xử lý theo từng batch 64 ảnh."""
    vec=[]
    for pos in range(0,len(ds),64):
        a=torch.stack([mobile_preprocess(image_for(r,data)) for r in ds.iloc[pos:pos+64].itertuples()])
        vec.append(backbone(a.to(device)).cpu())
    return torch.cat(vec)
def train_deep(ds,ys,data,out,outputs,predictions,args):
    """Huấn luyện hai mô hình deep: MobileNetV3 (transfer learning qua embedding) và Custom CNN, có class weight để cân bằng lớp."""
    device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    weights=compute_class_weight("balanced",classes=np.arange(N),y=ys["train"])
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    print("device",device,"weights",weights,flush=True)
    # MobileNet: freeze backbone, feature extraction once, train a new 6-way head.
    start=time.perf_counter()
    backbone=mobile_backbone(device)
    emb={s:mobile_emb(ds[s],data,backbone,device) for s in ds}
    head=nn.Sequential(nn.Dropout(.2),nn.Linear(emb["train"].shape[1],N))
    head=fit_deep("MobileNetV3",head,emb,ys,device,criterion,args.mobile_epochs,.003,6,False,out,outputs,predictions,{"backbone":"MobileNetV3-Small ImageNet1K V1, frozen","embedding_dim":emb["train"].shape[1],"class_weights":weights.tolist(),"input":"resize shorter side 256, center crop 224, ImageNet normalization"},start)
    # Cache pretrained weights for reproducible offline prediction.
    torch.save({k:v.cpu() for k,v in backbone.state_dict().items()},out/"MobileNetV3_backbone.pt")
    x={s:tensors(ds[s],data,96) for s in ds}
    seed_all()
    cnn=fit_deep("Custom_CNN",SmallCNN(),x,ys,device,criterion,args.cnn_epochs,.001,5,True,out,outputs,predictions,{"conv_channels":[16,32,64,96],"input":96,"class_weights":weights.tolist(),"augmentation":"horizontal flip, brightness 0.85–1.15"})
    return {"MobileNetV3":(backbone,head),"Custom_CNN":cnn},device

def predict_image(name,img,model,out,device):
    """Dự đoán chỉ số lớp cho một ảnh, định tuyến đúng đường xử lý theo loại mô hình (HOG, MobileNet hay CNN)."""
    if name in ("HOG_RF","HOG_SVM"):
        return int(model.predict(features(img)[None])[0])
    with torch.no_grad():
        if name=="MobileNetV3":
            body,head=model; return int(head(body(mobile_preprocess(img)[None].to(device))).argmax(1).item())
        x=torch.from_numpy(np.asarray(img.resize((96,96)),dtype=np.float32)/255).permute(2,0,1)[None].to(device)
        return int(model(x).argmax(1).item())

def analyze(out,ds,data,ys,outputs,predictions,deep_models,device):
    """Chọn mô hình tốt nhất theo validation F1, lưu metrics, vẽ biểu đồ so sánh/learning curve và đo robustness lẫn latency."""
    # Chọn duy nhất bằng validation F1, không chọn theo test.
    best=max(outputs,key=lambda k:outputs[k]["val"]["f1_macro"])
    print("SELECTED ON VALIDATION",best,flush=True)
    records=[]
    for name,m in outputs.items():
        records.append({"model":name,**{s+"_"+k:v for s in ["train","val","test"] for k,v in m[s].items()},"training_seconds":m["training_seconds"]})
    pd.DataFrame(records).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame({"file":ds["test"].file,"true":ys["test"],**{name:p["test"] for name,p in predictions.items()}}).to_csv(out/"test_predictions.csv",index=False)
    # So sánh metrics.
    fig,ax=plt.subplots(figsize=(9,4)); ix=np.arange(len(outputs)); width=.19
    for j,k in enumerate(["accuracy","precision_macro","recall_macro","f1_macro"]):
        ax.bar(ix+(j-1.5)*width,[outputs[n]["test"][k] for n in outputs],width,label=k.replace("_macro",""),color=["#1f6674","#589ea0","#9abf9b","#d99c43"][j])
    ax.set_xticks(ix,list(outputs)); ax.set_ylim(0,1.05); ax.set_ylabel("Test score"); ax.legend(ncol=4,fontsize=9); save_fig(out,"model_comparison.png")
    fig,ax=plt.subplots(figsize=(8,4))
    for j,s in enumerate(["train","val","test"]):
        ax.bar(ix+(j-1)*.25,[outputs[n][s]["f1_macro"] for n in outputs],.25,label=s)
    ax.set_xticks(ix,list(outputs)); ax.set_ylim(0,1.05); ax.set_ylabel("Macro-F1 (clean images)"); ax.legend(); save_fig(out,"generalization.png")
    fig,axs=plt.subplots(2,2,figsize=(10,8))
    for ax,(name,p) in zip(axs.ravel(),predictions.items()):
        cm=confusion_matrix(ys["test"],p["test"],labels=range(N)); ax.imshow(cm,cmap="Blues")
        ax.set_xticks(range(N),CLASSES,rotation=35,ha="right",fontsize=8); ax.set_yticks(range(N),CLASSES,fontsize=8)
        ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(N):
            for j in range(N): ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=9,color="white" if cm[i,j]>cm.max()/2 else "black")
    save_fig(out,"confusion_matrices.png")
    fig,axs=plt.subplots(2,2,figsize=(9,6))
    for i,name in enumerate(["Custom_CNN","MobileNetV3"]):
        h=pd.read_csv(out/(name+"_history.csv"))
        for s in ["train","val"]:
            axs[i,0].plot(h.epoch,h[s+"_loss"],marker=".",label=s); axs[i,1].plot(h.epoch,h[s+"_f1"],marker=".",label=s)
        axs[i,0].set_title(name+" loss"); axs[i,1].set_title(name+" macro-F1")
        for ax in axs[i]: ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    save_fig(out,"learning_curves.png")
    p=predictions[best]["test"]; err=np.flatnonzero(p!=ys["test"])
    fig,axs=plt.subplots(2,4,figsize=(10,5))
    for ax in axs.ravel(): ax.axis("off")
    for ax,idx in zip(axs.ravel(),err[:8]):
        r=ds["test"].iloc[idx]; ax.imshow(image_for(r,data)); ax.set_title(f"True: {CLASSES[ys['test'][idx]]}\nPred: {CLASSES[p[idx]]}",fontsize=9); ax.axis("off")
    if len(err)==0: axs[0,0].set_title("No test errors")
    save_fig(out,"error_examples.png")
    # Stress test: ảnh test biến đổi có nhãn gốc không đổi, không dùng để chọn mô hình.
    model=deep_models.get(best)
    if model is None: model=joblib.load(out/(best+".joblib"))
    robustness=[]
    for condition,fn in [("blur_radius_2",lambda im:im.filter(ImageFilter.GaussianBlur(2))),("brightness_0.55",lambda im:ImageEnhance.Brightness(im).enhance(.55))]:
        pred=[predict_image(best,fn(image_for(r,data)),model,out,device) for r in ds["test"].itertuples()]
        robustness.append({"condition":condition,**metrics(ys["test"],pred)})
    pd.DataFrame(robustness).to_csv(out/"robustness.csv",index=False)
    # Latency end-to-end for a single image incl. feature preprocessing, on this device only.
    latency={}
    for name in outputs:
        m=deep_models.get(name)
        if m is None: m=joblib.load(out/(name+".joblib"))
        sample=[image_for(r,data) for r in ds["test"].iloc[:25].itertuples()]
        for im in sample[:3]: predict_image(name,im,m,out,device)
        ts=[]
        for im in sample:
            if device.type=="cuda": torch.cuda.synchronize()
            t=time.perf_counter(); predict_image(name,im,m,out,device)
            if device.type=="cuda": torch.cuda.synchronize()
            ts.append((time.perf_counter()-t)*1000)
        latency[name]={"median_ms":float(np.median(ts)),"p95_ms":float(np.percentile(ts,95))}
    return best,robustness,latency

def main():
    """Điểm vào: đọc tham số dòng lệnh, tải dữ liệu, chia split, huấn luyện mọi mô hình và ghi tổng kết ra summary.json."""
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=Path("data/dataset-resized"))
    ap.add_argument("--out",type=Path,default=Path("results"))
    ap.add_argument("--cnn-epochs",type=int,default=18)
    ap.add_argument("--mobile-epochs",type=int,default=32)
    ap.add_argument("--cpu",action="store_true"); ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads); seed_all(); download(args.data)
    df,q=scan(args.data); manifest=split(df); manifest.to_csv(args.out/"manifest.csv",index=False)
    eda(manifest,args.data,args.out)
    ds={s:manifest[manifest.split==s].reset_index(drop=True) for s in ["train","val","test"]}
    ys={s:ds[s].label.to_numpy() for s in ds}
    print("Quality",q,"sizes",{s:len(d) for s,d in ds.items()},flush=True)
    outputs={}; predictions={}
    # Train deep first to start the most time-consuming part; test remains untouched for selection.
    deep_models,device=train_deep(ds,ys,args.data,args.out,outputs,predictions,args)
    train_classical(ds,ys,args.data,args.out,outputs,predictions)
    best,robustness,latency=analyze(args.out,ds,args.data,ys,outputs,predictions,deep_models,device)
    summary={"dataset_url":URL,"seed":SEED,"raw":q,"n":len(df),"sizes":{s:len(d) for s,d in ds.items()},"image_sizes":df.groupby(["width","height"]).size().reset_index(name="count").to_dict("records"),"models":outputs,"selected_by_val_macro_f1":best,"robustness":robustness,"latency":latency,"device":str(device),"threads":args.threads,"versions":{"torch":torch.__version__,"torchvision":__import__("torchvision").__version__,"sklearn":__import__("sklearn").__version__}}
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
if __name__=="__main__": main()
