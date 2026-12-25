"""Ứng dụng demo (tùy chọn): streamlit run app.py."""
from pathlib import Path
import json
import streamlit as st
from PIL import Image
import torch
from predict import load_model,predict
from train import CLASSES,VI
st.set_page_config(page_title="Smart Waste",page_icon="♻️")
st.title("Hệ thống phân loại rác thải thông minh")
st.caption("Đồ án môn Máy học · TrashNet · Một vật thể chính trong mỗi ảnh")
ROOT=Path(__file__).parent/"results"
if not (ROOT/"summary.json").exists():
    st.error("Chưa có checkpoint. Hãy chạy train.py."); st.stop()
report=json.loads((ROOT/"summary.json").read_text())
options=list(report["models"])
best=report["selected_by_val_macro_f1"]
selected=st.selectbox("Chọn mô hình",options,index=options.index(best))
@st.cache_resource
def get_model(name):
    torch.set_num_threads(4)
    return load_model(name,ROOT)
f=st.file_uploader("Tải ảnh rác thải (JPG/PNG)",type=["jpg","jpeg","png"])
if f:
    try:
        img=Image.open(f).convert("RGB"); st.image(img,caption="Ảnh đầu vào",width=350)
        result=predict(img,selected,get_model(selected))
        st.success("Dự đoán: "+result["label_vi"])
        if result["scores"] is not None:
            for c,v in sorted(result["scores"].items(),key=lambda x:-x[1]):
                st.progress(float(v),text=f"{VI[CLASSES.index(c)]}: {100*v:.1f}%")
            st.caption("Điểm softmax / xác suất từ Random Forest chưa được hiệu chuẩn; không phải độ chắc chắn tuyệt đối.")
        else: st.caption("SVM hiển thị nhãn, không chuyển decision score thành xác suất.")
    except Exception as e: st.error(f"Không thể xử lý ảnh: {e}")
st.info("Giới hạn: chỉ sáu lớp đã biết; ảnh ngoài phân phối, nhiều vật thể hoặc nền phức tạp có thể dự đoán sai. Không đưa ra hướng dẫn tái chế chính thức.")
