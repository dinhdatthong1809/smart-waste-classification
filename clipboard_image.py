"""Clipboard image component and strict decoding of its browser payload."""
import base64
from pathlib import Path
import streamlit as st

MAX_IMAGE_BYTES = 15 * 1024 * 1024

def decode_clipboard_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Dữ liệu clipboard không hợp lệ.")
    encoded=payload.get("base64")
    if not isinstance(encoded,str) or not encoded or len(encoded)>4*((MAX_IMAGE_BYTES+2)//3):
        raise ValueError("Ảnh trong clipboard không hợp lệ hoặc vượt quá 15 MB.")
    try:
        raw=base64.b64decode(encoded,validate=True)
    except (ValueError,TypeError) as exc:
        raise ValueError("Dữ liệu clipboard không hợp lệ.") from exc
    if not raw or len(raw)>MAX_IMAGE_BYTES:
        raise ValueError("Ảnh trong clipboard vượt quá giới hạn 15 MB.")
    return raw

def paste_component():
    renderer=st.components.v2.component(
        "smart_waste_clipboard",
        # A single plain uploader label doubles as the mounted clipboard listener.
        # No second dropzone or paste card is displayed.
        html="""<div class="paste-zone">Chọn ảnh JPEG, PNG hoặc WebP <span>· Ctrl+V / ⌘+V</span></div>""",
        css="""
.paste-zone{font-size:.9rem;line-height:1.4;color:var(--st-text-color)}
.paste-zone span{font-size:.8rem;color:#597569;white-space:nowrap}
""",
        js=Path(__file__).with_name("clipboard_paste.mjs").read_text(encoding="utf-8"),
    )
    return renderer(key="waste_clipboard",on_pasted_image_change=lambda:None,on_paste_error_change=lambda:None)
