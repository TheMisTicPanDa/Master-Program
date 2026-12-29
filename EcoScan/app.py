from datetime import datetime
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import html

from rembg import new_session, remove

from scripts import features as feat
from scripts.evaluate_models import load_model
from scripts.prepare_dataset import CLASSES

# Load your trained MobileNetV2 model once at startup
print("Loading MobileNetV2 model...")
model = load_model("mobilenetv2")
print("Model loaded!")

# Background removal: TrashNet objects were photographed on a plain white board,
# so we cut the item out and paste it on white before classifying. This stops
# cloth / paper backgrounds from being classified instead of the object.
print("Loading background-removal model...")
SEG_SESSION = new_session("u2net")
print("Background-removal model loaded!")

WHITE = (255, 255, 255)
MIN_MASK_FRACTION = 0.01  # below this the cut-out failed; fall back to the full photo
BOX_MARGIN = 0.08         # padding around the object, as a fraction of its size
# Mean gradient of the background pixels (0-255 grey levels per pixel at 224x168).
# Plain TrashNet-style boards score ~1, cloth / printed paper ~6. Removing the
# background on plain photos lowers accuracy, so only do it on textured ones.
TEXTURE_THRESHOLD = 5.0  # tuned on TrashNet test photos: 3 hurt plain photos, 6+ missed cloth


def background_texture(rgb):
    """How busy the background is: mean edge strength outside the object mask."""
    small = rgb.resize((224, 168), Image.Resampling.BILINEAR)
    alpha = np.asarray(remove(small, session=SEG_SESSION).getchannel("A"))
    background = alpha < 32
    if background.sum() < 500:  # object fills the frame; nothing to judge
        return 0.0
    grey = np.asarray(small.convert("L"), dtype=np.float32)
    dy, dx = np.gradient(grey)
    return float(np.hypot(dx, dy)[background].mean())


def isolate_object(rgb):
    """Return (model_input, found): the item on a white background, padded to MOBILE_SIZE."""
    rgba = remove(rgb, session=SEG_SESSION)
    mask = rgba.getchannel("A").point(lambda a: 255 if a > 128 else 0)
    bbox = mask.getbbox()
    area = np.count_nonzero(np.asarray(mask)) / (mask.width * mask.height)
    if bbox is None or area < MIN_MASK_FRACTION:
        return feat.resize(rgb, feat.MOBILE_SIZE), False

    left, top, right, bottom = bbox
    pad_x = int((right - left) * BOX_MARGIN)
    pad_y = int((bottom - top) * BOX_MARGIN)
    bbox = (max(0, left - pad_x), max(0, top - pad_y),
            min(rgba.width, right + pad_x), min(rgba.height, bottom + pad_y))

    cutout = rgba.crop(bbox)
    canvas = Image.new("RGB", cutout.size, WHITE)
    canvas.paste(cutout, mask=cutout.getchannel("A"))
    # pad (not crop) so the whole object stays visible at the model's aspect ratio
    return ImageOps.pad(canvas, feat.MOBILE_SIZE, method=Image.Resampling.BILINEAR, color=WHITE), True

# Recycling rules & bright color-coded banners (includes points for Profile tab)
MATERIAL_RULES = {
    "cardboard": {
        "badge": "RECYCLABLE",
        "bin": "Recycling Bin (Paper / Blue)",
        "category": "Cardboard",
        "gradient": "linear-gradient(135deg, #1d4ed8, #3b82f6)",
        "tip": "Flatten cardboard boxes and remove tape. Keep dry and avoid greasy food-soiled sections for recycling. Greasy pizza boxes or wet tissues go into general waste.",
        "points": 10,
    },
    "paper": {
        "badge": "RECYCLABLE",
        "bin": "Recycling Bin (Paper / Blue)",
        "category": "Paper",
        "gradient": "linear-gradient(135deg, #1d4ed8, #3b82f6)",
        "tip": "Keep dry and clean. Greasy pizza boxes or wet tissues go in general waste; do not put them into this bin.",
        "points": 10,
    },
    "glass": {
        "badge": "RECYCLABLE",
        "bin": "Recycling Bin (Glass / Green)",
        "category": "Glass Bottle / Jar",
        "gradient": "linear-gradient(135deg, #15803d, #22c55e)",
        "tip": "Rinse out liquids and remove metal lids. Handle broken glass carefully.",
        "points": 15,
    },
    "metal": {
        "badge": "RECYCLABLE",
        "bin": "Recycling Bin (Metal / Amber)",
        "category": "Metal (Aluminum / Tin)",
        "gradient": "linear-gradient(135deg, #d97706, #f59e0b)",
        "tip": "Empty and rinse food or drink cans before recycling.",
        "points": 15,
    },
    "plastic": {
        "badge": "RECYCLABLE (CHECK CODE)",
        "bin": "Recycling Bin (Plastic / Purple)",
        "category": "Plastic Packaging / Bottle",
        "gradient": "linear-gradient(135deg, #6d28d9, #8b5cf6)",
        "tip": "Please crush bottles to save space before recycling. Soft plastic bags usually go in general waste.",
        "points": 10,
    },
    "trash": {
        "badge": "NON-RECYCLABLE",
        "bin": "General Waste Bin",
        "category": "General Waste",
        "gradient": "linear-gradient(135deg, #334155, #64748b)",
        "tip": "Contaminated items, multi-layer wrappers, or Styrofoam cannot be recycled curbside.",
        "points": 5,
    },
    "clothes": {
        "badge": "TEXTILE RECYCLING / DONATION",
        "bin": "Textile / Fabric Collection Bin",
        "category": "Clothes / Fabric",
        "gradient": "linear-gradient(135deg, #db2777, #ec4899)",
        "tip": "Make sure clothes are clean and dry. Wearable items can be donated for other UM students; worn-out fabric goes to textile recycling.",
        "points": 20,
    },
    "others": {
        "badge": "SPECIAL HANDLING REQUIRED",
        "bin": "Special Handling Bin",
        "category": "Other Items",
        "gradient": "linear-gradient(135deg, #7c2d12, #991b1b)",
        "tip": "Items that do not fit into other categories require special handling. Please refer to UM campus recycling guidelines for proper disposal.",
        "points": 10,
    },
}

# Interactive OpenStreetMap / Leaflet HTML
_MAP_DOC = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    html, body, #bin-map { margin: 0; padding: 0; height: 100%; width: 100%; background: #0f172a; }
  </style>
</head>
<body>
  <div id="bin-map"></div>
  <script>
    var map = L.map('bin-map').setView([3.1283955671223502, 101.65061946855528], 17);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors'
    }).addTo(map);

    var bins = [
      {lat: 3.1281139960582944, lng: 101.6504528340588, name: "Faculty of Computer Science & IT", types: "Blue (Paper), Green (Glass), Amber (Metal), Purple (Plastic)"},
      {lat: 3.1298326536866115, lng: 101.64943804138049, name: "Dewan Sri Mutiara", types: "Blue (Cardboard), Green (Glass), Textile (Fabric), Purple (Plastic), General Waste Bin (Non-recyclable)"},
    ];
    bins.forEach(function(b) {
      L.marker([b.lat, b.lng]).addTo(map)
        .bindPopup("<b>" + b.name + "</b><br>" + b.types)
        .openPopup();
    });
  </script>
</body>
</html>"""

MAP_HTML = (
    '<div style="border-radius:14px; overflow:hidden; border:1px solid #27272a; margin-top:8px;">'
    f'<iframe srcdoc="{html.escape(_MAP_DOC)}" '
    'style="width:100%; height:380px; border:0; display:block;" '
    'loading="lazy"></iframe>'
    '</div>'
)

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg-page: #09090b;
  --surface: #111827;
  --surface-subtle: #1f2937;
  --border: #27272a;
  --text-primary: #f8fafc;
  --text-secondary: #94a3b8;
  --accent: #10b981;
  --accent-hover: #059669;
  --accent-soft: rgba(16, 185, 129, 0.12);
  --accent-border: rgba(16, 185, 129, 0.35);
}

body, .gradio-container {
  background: var(--bg-page) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
  color: var(--text-primary) !important;
}
#app-shell {
  max-width: 680px;
  margin: 24px auto !important;
  background: var(--surface) !important;
  border-radius: 18px !important;
  border: 1px solid var(--border) !important;
  box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.6) !important;
  overflow: hidden !important;
  padding: 0 0 20px 0 !important;
}
#app-header {
  background: linear-gradient(135deg, #064e3b 0%, #059669 100%);
  color: #fff;
  padding: 22px 26px;
}
#app-header h1 { margin: 0; font-size: 1.4rem; font-weight: 700; color: #fff !important; }
#app-header p { margin: 4px 0 0 0; font-size: 0.875rem; color: rgba(255,255,255,0.88) !important; }
#status-pill {
  margin: 14px 20px 8px 20px;
  padding: 8px 14px;
  border-radius: 10px;
  background: var(--accent-soft);
  color: #6ee7b7;
  border: 1px solid var(--accent-border);
  font-size: 0.82rem;
}
.result-banner {
  padding: 16px 18px;
  border-radius: 12px;
  color: #fff !important;
  margin-top: 6px;
}
.result-badge {
  display: inline-block;
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  background: rgba(255,255,255,0.2);
  padding: 3px 8px;
  border-radius: 999px;
  font-weight: 700;
  margin-bottom: 6px;
}
.result-title { font-size: 1.2rem; font-weight: 700; color: #fff !important; }
.result-sub { font-size: 0.85rem; color: rgba(255,255,255,0.92) !important; }
.details-box {
  background: #0f172a !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px;
  padding: 13px 15px;
  font-size: 0.875rem;
  color: var(--text-primary) !important;
  margin-top: 10px;
  line-height: 1.5;
}
.details-box strong { color: #f8fafc !important; }
.stat-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin: 10px 0 14px 0;
}
.stat-card {
  background: #0f172a;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  text-align: center;
}
.stat-num { font-size: 1.5rem; font-weight: 700; color: #10b981; }
.stat-label { font-size: 0.78rem; color: #94a3b8; margin-top: 2px; }
"""


def build_banner(label, confidence):
    rule = MATERIAL_RULES.get(label, MATERIAL_RULES["others"])
    low_note = (
        "<div style='margin-top:8px; color:#fcd34d; background:rgba(245,158,11,0.12); "
        "border:1px solid rgba(245,158,11,0.35); padding:6px 10px; border-radius:8px; font-size:0.8rem;'>"
        "⚠️ Low confidence — try one item on a plain background. (Glass and metal can look similar.)"
        "</div>"
        if confidence < 0.60
        else ""
    )
    return f"""
    <div class="result-banner" style="background:{rule['gradient']};">
      <div class="result-badge">{rule['badge']}</div>
      <div class="result-title">{rule['bin']}</div>
      <div class="result-sub">Category: {rule['category']} ({confidence:.1%} confidence) · +{rule['points']} Eco-Points</div>
    </div>
    <div class="details-box">
      <strong>Preparation & Recycling Tip:</strong> {rule['tip']}
      {low_note}
    </div>
    """


def render_profile_html(history):
    total_scans = len(history)
    total_points = sum(row["points"] for row in history)
    if total_scans > 0:
        counts = pd.Series([row["label"] for row in history]).value_counts()
        top_mat = counts.index[0].title()
    else:
        top_mat = "—"
    return f"""
    <div class="stat-grid">
      <div class="stat-card"><div class="stat-num">{total_scans}</div><div class="stat-label">Items Scanned</div></div>
      <div class="stat-card"><div class="stat-num">{total_points}</div><div class="stat-label">Eco-Points</div></div>
      <div class="stat-card"><div class="stat-num">{top_mat}</div><div class="stat-label">Top Material</div></div>
    </div>
    """


def history_df(history):
    if not history:
        return pd.DataFrame(columns=["Time", "Category", "Confidence", "Bin", "Points"])
    return pd.DataFrame([
        {
            "Time": r["time"],
            "Category": r["label"].title(),
            "Confidence": f"{r['confidence']:.1%}",
            "Bin": r["bin"],
            "Points": r["points"],
        }
        for r in reversed(history)
    ])


def classify_waste(image, history, remove_bg=True):
    history = list(history or [])
    if image is None:
        return (
            {},
            "<div class='details-box'>Upload or capture a photo of a single waste item to get started.</div>",
            history,
            render_profile_html(history),
            history_df(history),
            None,
        )

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    model_input = feat.resize(rgb, feat.MOBILE_SIZE)
    probabilities = model(np.asarray(model_input, dtype=np.uint8)[None, ...], training=False).numpy()[0]

    if remove_bg:
        # Retry on the cut-out object only when the background is visibly busy
        # (patterned cloth, printed paper). A "retry whenever the answer is clothes"
        # rule was tried and dropped: on real photos it turned genuine cloth items
        # into "paper" and did not fix smooth curtains either.
        if background_texture(rgb) > TEXTURE_THRESHOLD:
            cutout, found = isolate_object(rgb)
            if found:
                model_input = cutout
                probabilities = model(np.asarray(cutout, dtype=np.uint8)[None, ...], training=False).numpy()[0]
            else:
                print("Background removal found no object; classifying the full photo.")
    scores = {label: float(prob) for label, prob in zip(CLASSES, probabilities)}

    top_idx = int(probabilities.argmax())
    top_label = CLASSES[top_idx]
    confidence = float(probabilities[top_idx])
    rule = MATERIAL_RULES.get(top_label, MATERIAL_RULES["others"])

    history.append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "label": top_label,
        "confidence": confidence,
        "bin": rule["bin"],
        "points": rule["points"],
    })

    return (
        scores,
        build_banner(top_label, confidence),
        history,
        render_profile_html(history),
        history_df(history),
        model_input,
    )


def load_insights():
    cm_path = feat.RESULTS / "confusion_matrices.png"
    err_path = feat.RESULTS / "error_examples.jpg"
    cmp_path = feat.RESULTS / "test_comparison.csv"
    df = pd.read_csv(cmp_path) if cmp_path.exists() else pd.DataFrame({"Note": ["Run scripts/evaluate_models.py to populate results."]})
    return (
        str(cm_path) if cm_path.exists() else None,
        str(err_path) if err_path.exists() else None,
        df,
    )


with gr.Blocks(title="EcoBin Scan — Campus Waste Classifier", css=CUSTOM_CSS) as demo:
    history_state = gr.State([])

    with gr.Column(elem_id="app-shell"):
        gr.HTML(
            """
            <div id="app-header">
              <h1>♻️ EcoBin Scan</h1>
              <p>Scan campus waste, earn eco-points & locate the nearest recycling bin</p>
            </div>
            <div id="status-pill"> MobileNetV2 Scanner Ready — Upload or snap a photo!</div>
            """
        )

        with gr.Tabs():
            # TAB 1: SCANNER
            with gr.Tab("📸 Scan Waste"):
                image_input = gr.Image(type="pil", sources=["upload", "webcam"], label="Upload or Snap an Item")
                remove_bg_input = gr.Checkbox(value=True, label="Remove busy backgrounds (cloth, paper) before classifying")
                with gr.Row():
                    submit_btn = gr.Button("🔍 Classify Item", variant="primary")
                    clear_btn = gr.ClearButton(components=[image_input], value="Clear")
                banner_output = gr.HTML()
                label_output = gr.Label(num_top_classes=len(CLASSES), label="Confidence Scores")
                model_view = gr.Image(type="pil", label="What the model sees", interactive=False)

            # TAB 2: NEAREST BIN MAP
            with gr.Tab("📍 Bin Map"):
                gr.Markdown("Tap any pin on the map to see which recycling streams are available at that station.")
                gr.HTML(MAP_HTML)

            # TAB 3: PROFILE & HISTORY
            with gr.Tab("👤 Profile"):
                profile_summary = gr.HTML(render_profile_html([]))
                history_table = gr.Dataframe(
                    value=history_df([]),
                    headers=["Time", "Category", "Confidence", "Bin", "Points"],
                    interactive=False,
                    label="Recent Scans (This Session)",
                )

            # TAB 4: MODEL VISUALISATION & RESULTS
            with gr.Tab("📊 Model Insights"):
                cm_img, err_img, cmp_df = load_insights()
                gr.Dataframe(value=cmp_df, label="Model Test Comparison", interactive=False)
                if cm_img:
                    gr.Image(value=cm_img, label="Confusion Matrices (SVM vs MobileNetV2)", interactive=False)
                if err_img:
                    gr.Image(value=err_img, label="Most Frequent Errors", interactive=False)

    submit_btn.click(
        fn=classify_waste,
        inputs=[image_input, history_state, remove_bg_input],
        outputs=[label_output, banner_output, history_state, profile_summary, history_table, model_view],
    )
    clear_btn.click(
        fn=lambda: ({}, "", None),
        inputs=None,
        outputs=[label_output, banner_output, model_view],
    )


if __name__ == "__main__":
    demo.launch()