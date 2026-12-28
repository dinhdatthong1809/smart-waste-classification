"""Smart Waste AI Playground. Launch: streamlit run app.py"""
import io
import hashlib
from html import escape
import json
import time
from pathlib import Path
import warnings

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import torch

from predict import load_model, predict
from train import CLASSES, VI
from gradcam import gradcam
from clipboard_image import paste_component, decode_clipboard_payload, MAX_IMAGE_BYTES

ROOT = Path(__file__).resolve().parent / "results"
NAMES = {
    "MobileNetV3":"MobileNetV3-Small", "Custom_CNN":"Custom CNN",
    "HOG_SVM":"HOG + SVM", "HOG_RF":"HOG + Random Forest",
}
VI_MAP = dict(zip(CLASSES, VI))
COLORS = {"cardboard":"#9a632d","glass":"#078789","metal":"#64748b",
          "paper":"#476ea6","plastic":"#247b48","trash":"#6b7280"}

def info_icon(text, label):
    """Click-to-expand disclosure, hidden until the user clicks the icon."""
    return (
        f'<details class="info-pop"><summary aria-label="{escape(label)}" title="{escape(label)}">ⓘ</summary>'
        f'<div class="info-panel">{escape(text)}</div></details>'
    )

st.set_page_config(page_title="Smart Waste | AI Playground", page_icon="♻", layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f5f8f4;}
[data-testid="stHeader"] {background: rgba(245,248,244,.92);}
.block-container {max-width: 1240px; padding: 2.5rem 2rem 3rem;}
[data-testid="stSidebar"] {background: #e9f1eb;}
[data-testid="stMetric"] {background: #fff; border:1px solid #dce7dd; border-radius:14px; padding: 16px;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 16px;}
.stButton>button {border-radius:10px; font-weight:650;}
.hero {background:linear-gradient(120deg,#123c32 0%,#17654e 100%);
 color:white; padding:2rem 2.2rem; border-radius:20px; margin:0 0 1.4rem; }
.hero h1 {font-size:2.5rem; margin:0 0 .25rem; color:white; padding:0; line-height:1.1;}
.info-row {display:flex; align-items:center; gap:.45rem; position:relative;}
.info-row:has(.info-pop[open]) {z-index:3;}
.info-pop {display:inline-block; flex:0 0 auto; color:inherit;}
.info-pop summary {display:flex;align-items:center;justify-content:center;list-style:none;
 width:1.45rem;height:1.45rem;font-size:1.15rem;font-weight:600;color:#527365;
 border-radius:50%;cursor:pointer;line-height:1;user-select:none;}
.info-pop summary::-webkit-details-marker {display:none;}
.info-pop summary:hover,.info-pop summary:focus-visible {background:#dcebe0;}
.info-pop summary:focus-visible {outline:2px solid #17654e;outline-offset:2px;}
.info-pop[open] summary {color:#17654e;background:#dcebe0;}
.info-panel {position:absolute;left:0;top:calc(100% + 5px);box-sizing:border-box;
 width:min(100%,340px);min-width:160px; padding:11px 13px;background:#fff;color:#17382f;
 border:1px solid #cadece;border-radius:9px;box-shadow:0 5px 18px #17382f24;
 font-size:.82rem;font-weight:400;line-height:1.5;text-align:left;z-index:100;}
.hero .info-pop summary {color:#cde8d6;border:1px solid #cde8d680;}
.hero .info-pop summary:hover,.hero .info-pop[open] summary {background:#dcebe0;color:#17654e;}
.hero .info-panel {min-width:min(100%,280px);width:min(100%,420px);}
.latency-row {font-size:.84rem;color:#597569;line-height:1.35;}
.latency-row .info-panel {min-width:min(100%,220px);}
.threshold-row {font-size:.9rem;font-weight:500;}
.input-heading h3 {font-size:1.25rem;line-height:1.5;margin:0;padding:0;}
.eyebrow {font-size:.75rem;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:#b9ebc8;margin-bottom:.7rem;}
.pred {font-size:1.6rem;font-weight:750;color:#17654e;}
@media(max-width: 650px){.block-container{padding:1.3rem 1rem}.hero{padding:1.5rem}.hero h1{font-size:1.8rem}}
</style>
<div class="hero">
  <div class="eyebrow">Computer Vision · Machine Learning</div>
  <div class="info-row"><h1>Smart Waste</h1>""" + info_icon(
    "Kiểm thử phân loại rác thải bằng bốn mô hình, so sánh dự đoán và giải thích vùng ảnh mà mạng học sâu chú ý.",
    "Thông tin ứng dụng",
) + """</div>
</div>
""", unsafe_allow_html=True)

if not (ROOT/"summary.json").exists():
    st.error("Thiếu kết quả thực nghiệm. Hãy chạy train.py."); st.stop()
report=json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))

def available(name):
    """Kiểm tra checkpoint của mô hình đã tồn tại trong thư mục results hay chưa."""
    if name == "MobileNetV3":
        return (ROOT/"MobileNetV3.pt").exists()
    ext=".joblib" if name.startswith("HOG_") else ".pt"
    return (ROOT/(name+ext)).exists()

@st.cache_resource(show_spinner=False)
def get_model(name):
    """Tải mô hình theo tên và lưu cache để không phải tải lại giữa các lần dự đoán."""
    torch.set_num_threads(2)
    return load_model(name,ROOT)

def decode_image(raw):
    """Giải mã byte ảnh thành RGB, giới hạn dung lượng/kích thước và chỉ chấp nhận JPEG, PNG, WebP (chống ảnh độc hại)."""
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Ảnh phải nhỏ hơn 15 MB.")
    Image.MAX_IMAGE_PIXELS=25_000_000
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as read:
            if read.format not in {"JPEG","PNG","WEBP"}:
                raise ValueError("Chỉ hỗ trợ JPEG, PNG và WebP.")
            im=ImageOps.exif_transpose(read).convert("RGB")
            im.load()
    return im

def reset_prediction():
    """Xóa kết quả dự đoán và Grad-CAM đã lưu trong session để tránh hiển thị kết quả cũ."""
    st.session_state.pop("waste_prediction",None)
    st.session_state.pop("waste_cam",None)


def set_active_image(raw, name, source):
    """Đặt ảnh đang xử lý vào session (kèm tên và nguồn: upload/clipboard) và xóa kết quả dự đoán cũ."""
    st.session_state["active_image"]={"raw":raw,"name":name,"source":source}
    st.session_state.pop("image_error",None)
    reset_prediction()


def clear_active_image():
    """Gỡ ảnh đang xử lý khỏi session và đổi key uploader để xóa luôn file đã tải lên trước đó."""
    st.session_state.pop("active_image",None)
    st.session_state.pop("image_error",None)
    reset_prediction()
    # New uploader key clears any previous uploaded file when paste replaces it.
    st.session_state["upload_generation"]=st.session_state.get("upload_generation",0)+1


def on_upload_change(widget_key):
    """Callback khi người dùng tải/bỏ file: cập nhật ảnh đang xử lý theo file mới hoặc dọn sạch nếu đã bỏ chọn."""
    f=st.session_state.get(widget_key)
    if f is not None:
        set_active_image(f.getvalue(),f.name,"upload")
    elif st.session_state.get("active_image",{}).get("source")=="upload":
        st.session_state.pop("active_image",None)
        st.session_state.pop("image_error",None)
        reset_prediction()


with st.sidebar:
    st.header("Thiết lập")
    models = list(NAMES)
    default=[m for m in models if available(m)]
    chosen=st.multiselect("Mô hình kiểm thử",models,default=default,format_func=lambda x:NAMES[x])
    st.markdown(
        '<div class="info-row threshold-row">Ngưỡng cảnh báo điểm thấp' +
        info_icon("Nếu điểm dự đoán cao nhất nhỏ hơn ngưỡng, ứng dụng sẽ cảnh báo để bạn kiểm tra lại ảnh. Ngưỡng cao hơn sẽ cảnh báo nhiều hơn. Đây không phải phép đo độ chính xác hay cơ chế phát hiện ảnh ngoài phạm vi huấn luyện.",
                  "Thông tin về ngưỡng cảnh báo") + '</div>',unsafe_allow_html=True)
    threshold=st.slider("Ngưỡng cảnh báo điểm thấp",0.30,0.95,0.65,0.05,label_visibility="collapsed",format="%.2f")
    st.divider()
    st.markdown("**6 nhãn của TrashNet**")
    for c in CLASSES:
        st.markdown(f":{ 'green' if c=='plastic' else 'gray' }[●] {VI_MAP[c]}")
    st.divider()
    st.caption("Nguồn dữ liệu: [TrashNet](https://github.com/garythung/trashnet).")

play,results,about=st.tabs(["Kiểm thử ảnh","Kết quả thực nghiệm","Về mô hình"])

with play:
    left,right=st.columns([.94,1.15],gap="large")
    with left:
        st.markdown(
            '<div class="info-row input-heading"><h3>Ảnh đầu vào</h3>' +
            info_icon("Ảnh nên chứa một vật thể rác chính. Nền phức tạp và ảnh nhiều vật thể có thể gây nhầm lẫn.",
                      "Lưu ý về ảnh đầu vào") + '</div>',unsafe_allow_html=True)
        clipboard=paste_component()
        pasted=getattr(clipboard,"pasted_image",None)
        paste_error=getattr(clipboard,"paste_error",None)
        if pasted is not None:
            clear_active_image()
            try:
                raw=decode_clipboard_payload(pasted)
                set_active_image(raw,"Ảnh từ clipboard","paste")
            except ValueError as exc:
                st.session_state["image_error"]=str(exc)
        elif paste_error:
            clear_active_image()
            st.session_state["image_error"]=str(paste_error)

        upload_key=f"uploaded_photo_{st.session_state.get('upload_generation',0)}"
        st.file_uploader("Chọn hoặc dán ảnh JPEG, PNG hoặc WebP",type=["jpg","jpeg","png","webp"],
                         label_visibility="collapsed",key=upload_key,on_change=on_upload_change,args=(upload_key,))
        active=st.session_state.get("active_image")
        image=None
        key=None
        if active is not None:
            try:
                raw=active["raw"]
                image=decode_image(raw)
                key=hashlib.sha256(raw).hexdigest()
                st.image(image,caption=f"{image.width} × {image.height} px · {active['name']}",width="stretch")
            except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning):
                st.error("Không thể đọc ảnh. Hãy chọn ảnh hợp lệ, nhỏ hơn 15 MB và 25 megapixel.")
            st.button("Xóa ảnh",on_click=clear_active_image,width="stretch")
        elif st.session_state.get("image_error"):
            st.error(st.session_state["image_error"])
        run=st.button("Phân loại ảnh",type="primary",width="stretch",disabled=image is None or not chosen)
    with right:
        st.markdown(
            '<div class="info-row input-heading"><h3>Kết quả dự đoán</h3>' +
            info_icon("Kết quả sẽ xuất hiện tại đây sau khi bạn nhấn Phân loại ảnh. So sánh nhãn, điểm dự đoán (nếu có) và thời gian xử lý.",
                      "Thông tin về kết quả dự đoán") + '</div>',unsafe_allow_html=True)
        if run and image is not None:
            # Key identifies the exact image and selected models: never show stale results.
            outputs={}
            for name in chosen:
                if not available(name):
                    outputs[name]={"error":"Thiếu checkpoint; cần chạy train.py."}
                    continue
                try:
                    with st.spinner(f"Đang chạy {NAMES[name]}…"):
                        model=get_model(name)
                        start=time.perf_counter()
                        result=predict(image,name,model)
                        result["latency_ms"]=(time.perf_counter()-start)*1000
                        outputs[name]=result
                except (RuntimeError,OSError,ValueError,TypeError) as e:
                    outputs[name]={"error":f"Không tải/chạy được mô hình ({type(e).__name__}). Hãy kiểm tra checkpoint và dependencies."}
            st.session_state["waste_prediction"]={"key":key,"chosen":list(chosen),"outputs":outputs}
        current=None
        if image is not None:
            saved=st.session_state.get("waste_prediction")
            if saved and saved["key"]==key and saved["chosen"]==list(chosen):
                current=saved["outputs"]
        if current:
            good={n:r for n,r in current.items() if "error" not in r}
            for name,result in current.items():
                with st.container(border=True):
                    st.markdown(f"**{NAMES[name]}**")
                    if "error" in result:
                        st.warning(result["error"]); continue
                    st.markdown(f'<div class="pred">{result["label_vi"]}</div>',unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="info-row latency-row">{result["latency_ms"]:.1f} ms' +
                        info_icon("Thời gian xử lý lần dự đoán này (không gồm tải model).","Thông tin về thời gian xử lý") +
                        '</div>',unsafe_allow_html=True)
                    if result["scores"] is not None:
                        scores=sorted(result["scores"].items(),key=lambda i:-i[1])
                        top=scores[0][1]
                        if top < threshold:
                            st.warning("Điểm cao nhất dưới ngưỡng — kiểm tra ảnh thủ công.")
                        with st.expander(f"Điểm cao nhất: {top:.1%}",expanded=name=="MobileNetV3"):
                            for cls,v in scores:
                                st.progress(float(v),text=f"{VI_MAP[cls]}  {v:.1%}")
                            st.caption("Softmax hoặc xác suất biểu quyết RF chưa hiệu chuẩn; không phải độ chắc chắn tuyệt đối.")
                    else:
                        st.caption("SVM dự đoán nhãn từ decision function; không xuất xác suất để tránh so sánh sai.")
            if len(good)>1:
                st.write("**So sánh mô hình**")
                rows=[{"Mô hình":NAMES[n],"Nhãn":r["label_vi"],"Điểm cao nhất":f'{max(r["scores"].values()):.1%}' if r["scores"] else "—",
                       "Thời gian (ms)":round(r["latency_ms"],1),"Macro-F1 test":f'{report["models"][n]["test"]["f1_macro"]:.2%}'} for n,r in good.items()]
                st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
                if len({r["class"] for r in good.values()})>1:
                    st.caption("Các mô hình không đồng thuận. Đây là dấu hiệu cần xem xét ảnh; không phải phép xác định nhãn đúng.")
    if current:
        deep=[n for n in ("MobileNetV3","Custom_CNN") if n in current and "error" not in current[n]]
        if deep:
            st.divider()
            st.subheader("Giải thích dự đoán bằng Grad-CAM")
            cam_name=st.selectbox("Mô hình CNN",deep,format_func=lambda n:NAMES[n])
            target=CLASSES.index(current[cam_name]["class"])
            if st.button("Hiển thị Grad-CAM",type="secondary"):
                with st.spinner("Đang tính gradient…"):
                    try:
                        cam=gradcam(image,cam_name,get_model(cam_name),target)
                        st.session_state["waste_cam"]={"key":key,"name":cam_name,"cam":cam}
                    except (RuntimeError,ValueError,OSError):
                        st.error("Không tính được Grad-CAM cho ảnh này.")
            saved=st.session_state.get("waste_cam")
            if saved and saved["key"]==key and saved["name"]==cam_name:
                cam=saved["cam"]
                a,b=st.columns(2)
                a.image(cam["input"],caption="Ảnh thực sự đưa vào model",width="stretch")
                b.image(cam["overlay"],caption=f"Grad-CAM · {VI_MAP[cam['class']]}",width="stretch")
                if not cam["informative"]:
                    st.warning("Không tìm thấy vùng nổi bật có biến thiên đáng kể.")
                st.caption("Màu nóng biểu diễn đóng góp dương tương đối vào logit của lớp được dự đoán. Không phải vị trí vật thể, xác suất hay bằng chứng mô hình đúng.")
    st.warning("Giới hạn: mô hình chỉ phân loại sáu nhãn đã học; ảnh người, thú cưng hoặc đồ vật khác vẫn có thể bị gán vào một lớp rác. Không dùng kết quả để xử lý rác nguy hại.")

with results:
    st.subheader("Thực nghiệm trên 379 ảnh test")
    best=report["selected_by_val_macro_f1"]
    m=report["models"][best]["test"]
    a,b,c=st.columns(3)
    a.metric("Accuracy · MobileNetV3",f'{m["accuracy"]:.2%}')
    b.metric("Macro-F1 · MobileNetV3",f'{m["f1_macro"]:.2%}')
    c.metric("Ảnh sau làm sạch",f'{report["n"]:,}'.replace(","," "))
    df=pd.read_csv(ROOT/"metrics.csv")
    data=df[["model","test_accuracy","test_precision_macro","test_recall_macro","test_f1_macro"]].copy()
    data["model"]=data["model"].map(NAMES)
    data=data.set_index("model")
    st.bar_chart(data[["test_accuracy","test_f1_macro"]].rename(columns={"test_accuracy":"Accuracy","test_f1_macro":"Macro-F1"}))
    st.dataframe(data.style.format("{:.2%}"),width="stretch")
    c,d=st.columns(2)
    c.image(str(ROOT/"class_distribution.png"),caption="Phân bố train, validation và test",width="stretch")
    d.image(str(ROOT/"generalization.png"),caption="So sánh khả năng tổng quát hóa",width="stretch")
    st.subheader("Confusion Matrix")
    selected=st.selectbox("Mô hình đánh giá",models,format_func=lambda x:NAMES[x],key="confusion")
    cm=pd.read_csv(ROOT/f"{selected}_confusion.csv",index_col=0)
    cm.index=[VI_MAP.get(x,x) for x in cm.index]
    cm.columns=[VI_MAP.get(x,x) for x in cm.columns]
    st.dataframe(cm.style.background_gradient(cmap="Greens",axis=None),width="stretch")
    st.caption("Hàng = nhãn thật · Cột = nhãn dự đoán. Kết quả đã lưu từ lần thí nghiệm, không phải đánh giá ảnh vừa tải.")
    st.image(str(ROOT/"learning_curves.png"),caption="Learning curves của hai mô hình CNN",width="stretch")

with about:
    st.subheader("Từ ảnh đến nhãn")
    a,b=st.columns(2)
    with a:
        st.markdown("**HOG + SVM / Random Forest**")
        st.write("Resize 96×96, trích 1.764 đặc trưng cạnh HOG và 48 đặc trưng màu RGB. SVM dùng RBF; Random Forest dùng tập hợp cây quyết định.")
        st.markdown("**Custom CNN**")
        st.write("Bốn khối tích chập học đặc trưng từ pixel, kết hợp pooling và lớp phân loại tuyến tính.")
    with b:
        st.markdown("**MobileNetV3-Small**")
        st.write("Transfer learning: đóng băng backbone ImageNet, huấn luyện head nhận 576 đặc trưng để phân loại sáu lớp.")
        st.markdown("**Lý do chọn Macro-F1**")
        st.write("Mỗi lớp có trọng số như nhau khi đánh giá, giúp không che lấp hiệu suất thấp của lớp Trash ít mẫu.")
    st.markdown("**Dữ liệu:** 2.527 ảnh gốc; loại 6 ảnh trùng nội dung nhưng nhãn mâu thuẫn; chia stratified 1.764/378/379 (seed 42). Mô hình tốt nhất được chọn trên validation.")
