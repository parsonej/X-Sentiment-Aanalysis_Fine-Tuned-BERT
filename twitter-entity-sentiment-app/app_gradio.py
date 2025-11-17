import os
import sys
import types
import html
from typing import Dict, List, Tuple
from pathlib import Path

# --- Shim to avoid optional audio import issues (no install needed)
try:
    import pyaudioop  # type: ignore
except ModuleNotFoundError:
    sys.modules["pyaudioop"] = types.ModuleType("pyaudioop")

import torch
from transformers import pipeline
import gradio as gr

# ===================== Config =====================
MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/model")
MAX_LEN   = int(os.getenv("MAX_LEN", "128"))
TITLE     = "Twitter Entity Sentiment (Fine-Tuned BERT)"
DESC      = "Enter a tweet and get sentiment probabilities + highlighted impactful words."

# Neutral decision rule defaults (sliders override at runtime)
NEUTRAL_MARGIN_DEFAULT   = float(os.getenv("NEUTRAL_MARGIN", "0.12"))  # if |top-2nd| < margin → neutral
CONFIDENCE_FLOOR_DEFAULT = float(os.getenv("CONFIDENCE_FLOOR", "0.55"))  # if top prob < floor → neutral

# Host/port for local link
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "7860"))

# Validate model dir
if not Path(MODEL_DIR).exists():
    raise FileNotFoundError(
        f"MODEL_DIR '{MODEL_DIR}' not found. Put your model/tokenizer files there or set MODEL_DIR."
    )

# ===================== Model =====================
device = 0 if torch.cuda.is_available() else -1
clf = pipeline(
    "sentiment-analysis",
    model=str(MODEL_DIR),
    tokenizer=str(MODEL_DIR),
    return_all_scores=True,
    device=device
)
tok = clf.tokenizer
model = clf.model.eval()

# Label ↔ id maps (normalized to lower-case)
ID2LABEL = {int(k): v.lower() for k, v in model.config.id2label.items()}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

def _label_to_id_safe(label: str) -> int:
    """Case-insensitive label → id; fallback to 0 if unseen."""
    return LABEL2ID.get(label.lower(), 0)

# ===================== Helpers =====================
def highlight_html(text: str, spans: List[Tuple[int, int, float]]) -> str:
    """
    Return HTML with background highlight for (start,end,importance) spans in [0,1].
    Uses html.escape to avoid injecting HTML from user text.
    """
    if not text:
        return ""
    if not spans:
        return f"<div style='font-family:system-ui,Arial;'>{html.escape(text)}</div>"

    spans = sorted(spans, key=lambda s: (s[0], s[1]))
    parts: List[str] = []
    pos = 0
    n = len(text)

    for start, end, score in spans:
        start = max(0, min(start, n))
        end   = max(0, min(end, n))
        if start <= pos:
            start = pos
        if end <= start:
            continue

        # plain text before highlight
        if start > pos:
            parts.append(html.escape(text[pos:start]))

        # color intensity (alpha)
        alpha = 0.18 + 0.42 * float(score)  # soft → strong
        snippet = html.escape(text[start:end])
        parts.append(
            f"<span style='background:hsla(12,95%,60%,{alpha});'>{snippet}</span>"
        )
        pos = end

    if pos < n:
        parts.append(html.escape(text[pos:]))

    return f"<div style='font-family:system-ui,Arial; line-height:1.6'>{''.join(parts)}</div>"

def softmax_bar_html(scores: Dict[str, float]) -> str:
    """
    Render a simple horizontal probability bar chart using HTML/CSS only.
    """
    if not scores:
        return "<div style='font-family:system-ui,Arial;'>No scores yet.</div>"

    items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    rows = []
    for label, p in items:
        pct = f"{p*100:.2f}%"
        width = f"{p*100:.2f}%"
        rows.append(f"""
        <div style="margin:6px 0;">
          <div style="display:flex;justify-content:space-between;
                      font-family:system-ui,Arial;font-size:14px;">
            <span><b>{html.escape(label)}</b></span><span>{pct}</span>
          </div>
          <div style="height:10px;background:#eee;border-radius:6px;overflow:hidden;">
            <div style="height:10px;width:{width};
                        background:linear-gradient(90deg,#7aaafb,#1f6feb);"></div>
          </div>
        </div>""")
    return "<div style='max-width:640px'>" + "\n".join(rows) + "</div>"

@torch.no_grad()
def pipeline_scores(text: str) -> Dict[str, float]:
    """Get label->prob from the HF pipeline; normalized to lower-case keys."""
    out = clf(text, truncation=True, max_length=MAX_LEN)[0]
    return {d["label"].lower(): float(d["score"]) for d in out}

def gradient_importance(text: str, target_label: str) -> List[Tuple[int, int, float]]:
    """
    Compute token importance for a specific target_label via grad-norm
    w.r.t input embeddings; map tokens back to char spans.
    """
    if not text.strip():
        return []

    # Tokenize with offsets
    enc = tok(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=MAX_LEN
    )
    enc = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}

    offsets = enc["offset_mapping"][0].tolist()
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    # Embeddings with grad
    emb_layer = model.get_input_embeddings()
    embeddings = emb_layer(input_ids)
    embeddings.retain_grad()

    # Forward with inputs_embeds
    outputs = model(inputs_embeds=embeddings, attention_mask=attention_mask)
    logits = outputs.logits  # [1, num_labels]

    # Choose the requested target label id (not always argmax)
    target_id = _label_to_id_safe(target_label)

    # Backprop that specific logit
    model.zero_grad(set_to_none=True)
    loss = logits[0, target_id]
    loss.backward()

    grads = embeddings.grad[0]
    token_imp = grads.norm(dim=1) * attention_mask[0]

    token_imp = token_imp.detach().cpu()
    kept = []
    for i, (s, e) in enumerate(offsets):
        # skip specials mapping to (0,0)
        if s == 0 and e == 0:
            continue
        kept.append((s, e, float(token_imp[i])))

    if not kept:
        return []

    # Normalize to [0,1]
    max_val = max((v for (_, _, v) in kept), default=1.0)
    if max_val <= 1e-12:
        max_val = 1.0
    spans = [(s, e, v / max_val) for (s, e, v) in kept]

    # Merge adjacent spans with similar scores (optional smoothing)
    merged: List[Tuple[int, int, float]] = []
    for s, e, v in sorted(spans, key=lambda t: (t[0], t[1])):
        if merged and s == merged[-1][1] and abs(v - merged[-1][2]) < 0.05:
            ps, pe, pv = merged[-1]
            merged[-1] = (ps, e, (pv + v) / 2.0)
        else:
            merged.append((s, e, v))
    return merged

def predict_with_explanations(text: str, neutral_margin: float, conf_floor: float):
    # Debug print so you can see in terminal that the function is being called
    print(f"[predict_with_explanations] text='{text[:40]}...', nm={neutral_margin}, cf={conf_floor}")
    sys.stdout.flush()

    text = (text or "").strip()
    if not text:
        # No text: return safe defaults
        return "Error: Empty input", {}, "", "<div>No probabilities: empty input.</div>"

    # 1) Probabilities
    scores = pipeline_scores(text)  # {'positive': p, 'neutral': q, 'negative': r}
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0

    # 2) Decision with sliders:
    #    If low confidence OR top-two too close -> force 'neutral'
    final_label = top_label
    if (top_score < conf_floor) or (abs(top_score - second_score) < neutral_margin):
        final_label = "neutral"

    # 3) Highlights for the *final* label (so sliders change saliency)
    try:
        spans = gradient_importance(text, final_label)
        highlights = highlight_html(text, spans)
    except Exception as e:
        # Fallback: no highlights, but don't break the app
        err_msg = f"Could not compute highlights (internal error): {str(e)}"
        print("[gradient_importance ERROR]", err_msg)
        sys.stdout.flush()
        highlights = (
            "<div style='font-family:system-ui,Arial;color:#b00;'>"
            + html.escape(err_msg) +
            "</div>"
        )

    # 4) HTML bar chart
    bars_html = softmax_bar_html(scores)

    return (
        f"{final_label} ({top_score:.2%})",
        {k: round(v, 4) for k, v in scores.items()},
        highlights,
        bars_html,
    )

# ===================== UI =====================
with gr.Blocks(title=TITLE, theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"# {TITLE}\n{DESC}")

    with gr.Row():
        inp = gr.Textbox(label="Tweet text", lines=4, placeholder="Type a tweet...")

    with gr.Row():
        nm = gr.Slider(
            0.0, 0.30,
            value=NEUTRAL_MARGIN_DEFAULT,
            step=0.01,
            label="Neutral margin (|top−2nd|): higher = more neutral"
        )
        cf = gr.Slider(
            0.0, 1.0,
            value=CONFIDENCE_FLOOR_DEFAULT,
            step=0.01,
            label="Confidence floor: higher = more neutral"
        )

    with gr.Row():
        btn = gr.Button("Predict", variant="primary")

    with gr.Row():
        out_top    = gr.Textbox(label="Final prediction", interactive=False)
    with gr.Row():
        out_scores = gr.JSON(label="All probabilities")
    with gr.Row():
        out_high   = gr.HTML(label="Word importance (highlighted)")
    with gr.Row():
        out_bars   = gr.HTML(label="Probability bar chart")

    btn.click(
        predict_with_explanations,
        inputs=[inp, nm, cf],
        outputs=[out_top, out_scores, out_high, out_bars]
    )

if __name__ == "__main__":
    demo.launch(server_name=HOST, server_port=PORT)
