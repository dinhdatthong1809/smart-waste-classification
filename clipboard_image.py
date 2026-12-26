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
        html="""<div class="paste-zone" tabindex="0" role="region" aria-label="Dán ảnh từ clipboard">
          <div class="paste-title">Dán ảnh từ clipboard</div>
          <div class="paste-hint">Copy ảnh rồi nhấn <kbd>Ctrl</kbd> + <kbd>V</kbd> hoặc <kbd>⌘</kbd> + <kbd>V</kbd></div>
        </div>""",
        css="""
.paste-zone{box-sizing:border-box;padding:16px 12px;border:1px dashed #9ab9a7;
 text-align:center;background:#edf5ee;border-radius:12px;color:var(--st-text-color);
 outline:none;transition:border-color .15s}
.paste-zone:focus-visible{outline:2px solid var(--st-primary-color);outline-offset:2px;border-color:var(--st-primary-color)}
.paste-title{font-weight:650;font-size:.96rem}
.paste-hint{margin-top:6px;line-height:1.5;font-size:.84rem;color:#426455}
kbd{font-family:inherit;padding:2px 5px;border-radius:4px;background:white;border:1px solid #caddce;color:#244a36;font-size:.8rem}
""",
        js=Path(__file__).with_name("clipboard_paste.mjs").read_text(encoding="utf-8"),
    )
    return renderer(key="waste_clipboard",on_pasted_image_change=lambda:None,on_paste_error_change=lambda:None)
