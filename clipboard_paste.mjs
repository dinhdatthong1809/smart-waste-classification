// Streamlit v2 component: only reads clipboard data during an explicit paste.
// No polling, async clipboard permission, or processing of text-only pastes.
export default function mountClipboard(component) {
  const { parentElement, setTriggerValue } = component;
  const target = parentElement.querySelector(".paste-zone");
  if (!target) return;
  const MAX_BYTES = 15 * 1024 * 1024;
  let mounted = true;
  let reader = null;

  function onPaste(event) {
    // The component lives in the image-test tab. Ignore pastes when it is hidden.
    if (!target.isConnected || target.getClientRects().length === 0) return;
    const clipboard = event.clipboardData;
    if (!clipboard) return;
    const item = Array.from(clipboard.items || []).find(
      (entry) => entry.kind === "file" && entry.type.startsWith("image/")
    );
    const file = item?.getAsFile() || Array.from(clipboard.files || []).find(
      (entry) => entry.type.startsWith("image/")
    );
    if (!file) return; // Text, URLs, and other clipboard content are left untouched.
    event.preventDefault();
    event.stopPropagation();
    if (reader && reader.readyState === FileReader.LOADING) reader.abort();
    if (file.size > MAX_BYTES) {
      setTriggerValue("paste_error", "Ảnh trong clipboard vượt quá giới hạn 15 MB.");
      return;
    }

    const current = new FileReader();
    reader = current;
    current.onload = () => {
      if (!mounted || reader !== current) return;
      const encoded = typeof current.result === "string" ? current.result.split(",", 2)[1] : null;
      if (!encoded) {
        setTriggerValue("paste_error", "Không đọc được ảnh từ clipboard.");
        return;
      }
      setTriggerValue("pasted_image", {
        name: file.name || "clipboard.png",
        mime: file.type,
        base64: encoded,
      });
    };
    current.onerror = () => {
      if (mounted && reader === current) {
        setTriggerValue("paste_error", "Không đọc được ảnh từ clipboard.");
      }
    };
    current.readAsDataURL(file);
  }

  document.addEventListener("paste", onPaste, true);
  // A Streamlit rerun/unmount must not register duplicate listeners.
  return () => {
    mounted = false;
    document.removeEventListener("paste", onPaste, true);
    if (reader && reader.readyState === FileReader.LOADING) reader.abort();
  };
}
