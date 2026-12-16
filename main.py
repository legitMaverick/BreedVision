
import os
import io
import json

import torch
import torch.nn.functional as F

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from classes import BREED_CLASSES, SPECIES_CLASSES
from model import load_trained_model, transform
from dog_model import DogBreedClassifier
from cat_model import CatBreedClassifier

from torchvision import transforms as T


# ---------------- PATHS ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CATTLE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "breedvision_model_recovered.pth"
)

DOG_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "dog_breed_best.pth"
)

DOG_CLASSES_PATH = os.path.join(
    BASE_DIR,
    "models",
    "dog_classes.json"
)

CAT_MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "cat_breed_best.pth"
)

CAT_CLASSES_PATH = os.path.join(
    BASE_DIR,
    "models",
    "cat_classes.json"
)


# ---------------- DEVICE ----------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ---------------- LOAD CATTLE / BUFFALO MODEL ----------------

print("\nLoading cattle/buffalo model...")

cattle_model, cattle_device = load_trained_model(
    CATTLE_MODEL_PATH,
    num_breeds=len(BREED_CLASSES)
)

print("Cattle/buffalo model loaded!")


# ---------------- LOAD DOG CLASS LABELS ----------------

print("\nLoading dog breed classes...")

with open(DOG_CLASSES_PATH, "r") as f:
    dog_class_to_idx = json.load(f)

dog_class_to_idx = {
    name: int(index)
    for name, index in dog_class_to_idx.items()
}

dog_idx_to_class = {
    index: name
    for name, index in dog_class_to_idx.items()
}

NUM_DOG_CLASSES = len(dog_class_to_idx)


# ---------------- LOAD DOG MODEL ----------------

print("\nLoading dog breed model...")

dog_model = DogBreedClassifier(
    num_classes=NUM_DOG_CLASSES,
    pretrained=False
).to(device)

dog_checkpoint = torch.load(
    DOG_MODEL_PATH,
    map_location=device,
    weights_only=True
)

dog_model.load_state_dict(
    dog_checkpoint["model_state_dict"]
)

dog_model.eval()

print("Dog model loaded!")
print("Dog classes:", NUM_DOG_CLASSES)


# ---------------- LOAD CAT MODEL ----------------

print("\nLoading cat breed model...")

with open(CAT_CLASSES_PATH, "r", encoding="utf-8") as f:
    cat_classes = json.load(f)

cat_model = CatBreedClassifier(num_classes=len(cat_classes), pretrained=False).to(device)
cat_checkpoint = torch.load(
    CAT_MODEL_PATH,
    map_location=device,
    weights_only=True
)
cat_model.load_state_dict(cat_checkpoint["model_state_dict"])
cat_model.eval()

NUM_CAT_CLASSES = len(cat_classes)
print("Cat model loaded!")
print("Cat classes:", NUM_CAT_CLASSES)


# ---------------- DOG TRANSFORM ----------------

dog_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------- FASTAPI ----------------

app = FastAPI(
    docs_url=None,
    redoc_url=None
)


# ---------------- HOME PAGE ----------------

@app.get("/", response_class=HTMLResponse)
def home():

    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <meta name="theme-color" content="#05070D">
        <title>BreedVision AI</title>

        <style>
            :root {
                color-scheme: dark;
                --bg: #05070D;
                --panel: #0B101A;
                --panel-soft: #0E1623;
                --field: #111827;
                --border: #202938;
                --lime: #A3E635;
                --cyan: #22D3EE;
                --text: #F1F5F9;
                --muted: #8491A5;
                --track: #202938;
                --shadow: rgba(0,0,0,.42);
            }

            body.light {
                color-scheme: light;
                --bg: #F3F6FA;
                --panel: #FFFFFF;
                --panel-soft: #F7FAFC;
                --field: #EEF2F7;
                --border: #DCE3EC;
                --lime: #4D7C0F;
                --cyan: #0E7490;
                --text: #172033;
                --muted: #64748B;
                --track: #DCE3EC;
                --shadow: rgba(15,23,42,.08);
            }

            * { box-sizing: border-box; }

            body {
                margin: 0;
                min-height: 100vh;
                background:
                    radial-gradient(ellipse at 12% 5%, rgba(34,211,238,.075), transparent 34%),
                    radial-gradient(ellipse at 90% 35%, rgba(163,230,53,.055), transparent 32%),
                    var(--bg);
                color: var(--text);
                font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                transition: background .25s ease, color .25s ease;
            }

            .shell { width: min(1120px, 100% - 40px); margin: 0 auto; padding: 28px 0 56px; }

            .topbar {
                display:flex; align-items:center; justify-content:space-between;
                gap:16px; margin-bottom:38px;
            }

            .brand { display:flex; align-items:center; gap:12px; }
            .brand-mark {
                width:42px; height:42px; display:grid; place-items:center;
                border-radius:13px; background:var(--lime); color:#101608;
                font-size:21px; font-weight:900; box-shadow:0 8px 25px rgba(163,230,53,.14);
            }
            .brand-name { font-size:18px; font-weight:800; letter-spacing:-.5px; }
            .brand-sub { color:var(--muted); font-size:11px; margin-top:1px; letter-spacing:.08em; text-transform:uppercase; }

            .theme-btn {
                border:1px solid var(--border); background:var(--panel);
                color:var(--text); border-radius:12px; padding:10px 14px;
                font-weight:650; cursor:pointer; transition:.2s;
            }
            .theme-btn:hover { border-color:var(--cyan); transform:translateY(-1px); }

            .hero { margin-bottom:25px; }
            .eyebrow {
                display:inline-flex; align-items:center; gap:8px; color:var(--lime);
                font-size:11px; font-weight:800; letter-spacing:.13em; text-transform:uppercase;
                margin-bottom:12px;
            }
            .eyebrow:before { content:""; width:7px; height:7px; border-radius:50%; background:var(--lime); box-shadow:0 0 12px var(--lime); }
            .hero h1 { display:block; margin:0; font-size:clamp(32px,5vw,48px) !important; line-height:1.12 !important; letter-spacing:-1.5px; font-weight:850; white-space:normal; }
            .hero p { margin:12px 0 0; color:var(--muted); max-width:620px; line-height:1.7; font-size:14px; }

            .workspace {
                display:grid; grid-template-columns:minmax(0,1.05fr) minmax(0,.95fr);
                gap:18px; align-items:stretch;
            }

            .panel {
                background:var(--panel); border:1px solid var(--border);
                border-radius:22px; padding:22px;
                box-shadow:0 18px 55px var(--shadow);
                min-width:0; transition:background .25s,border-color .25s;
            }

            .panel-heading { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }
            .panel-title { font-size:15px; font-weight:800; letter-spacing:-.2px; }
            .panel-hint { color:var(--muted); font-size:12px; margin-top:4px; }
            .step-tag {
                border:1px solid var(--border); color:var(--muted); border-radius:999px;
                padding:6px 10px; font-size:10px; font-weight:800; letter-spacing:.08em;
            }

            label { display:block; color:var(--muted); font-size:12px; font-weight:700; margin-bottom:8px; }
            select, input[type=file] {
                width:100%; min-height:47px; border:1px solid var(--border);
                background:var(--field); color:var(--text); border-radius:12px;
                padding:11px 12px; font:inherit; font-size:13px;
            }
            select { margin-bottom:16px; }
            input[type=file] { cursor:pointer; }
            input[type=file]::file-selector-button {
                border:0; border-radius:8px; background:var(--lime); color:#101608;
                padding:8px 12px; margin-right:10px; font-weight:800; cursor:pointer;
            }

            .drop-zone {
                border:1px dashed #46566C; border-radius:16px; background:var(--panel-soft);
                padding:16px; text-align:center; transition:.2s;
            }
            .drop-zone:focus-within, .drop-zone:hover, .drop-zone.dragover {
                border-color:var(--cyan); background:rgba(34,211,238,.06);
            }
            .upload-help { color:var(--muted); font-size:11px; margin-top:8px; line-height:1.5; }
            .loading { display:none; align-items:center; gap:10px; color:var(--cyan); font-size:12px; margin-top:12px; }
            .spinner { width:16px; height:16px; border:2px solid var(--border); border-top-color:var(--cyan); border-radius:50%; animation:spin .7s linear infinite; }
            @keyframes spin { to { transform:rotate(360deg); } }
            .warning { display:none; padding:11px 13px; border:1px solid rgba(251,191,36,.35); background:rgba(251,191,36,.08); color:#FBBF24; border-radius:12px; font-size:12px; line-height:1.55; margin:14px 0; }
            .top3 { margin-top:18px; padding-top:16px; border-top:1px solid var(--border); }
            .top3 h3 { margin:0 0 12px; font-size:12px; }
            .top-item { margin:11px 0; }
            .top-item-head { display:flex; justify-content:space-between; gap:10px; font-size:11px; margin-bottom:6px; }
            .top-item-head span:first-child { color:var(--text); font-weight:700; }
            .top-item-head strong { color:var(--muted); }
            .heatmap-wrap { display:none; margin-top:17px; }
            .heatmap-wrap img { width:100%; max-height:280px; object-fit:contain; border-radius:12px; border:1px solid var(--border); }
            .heatmap-wrap p { color:var(--muted); font-size:10px; line-height:1.5; }
            .preview-wrap {
                margin-top:14px; min-height:190px; display:grid; place-items:center;
                border:1px solid var(--border); border-radius:15px; overflow:hidden;
                background:var(--bg); padding:8px;
            }
            #previewImg { display:none; max-width:100%; max-height:290px; object-fit:contain; border-radius:10px; }
            .preview-placeholder { color:var(--muted); font-size:12px; line-height:1.6; }
            .preview-placeholder span { display:block; font-size:30px; margin-bottom:7px; }

            .primary-btn {
                width:100%; border:0; border-radius:12px; margin-top:15px;
                background:var(--lime); color:#101608; padding:14px 16px;
                font-size:13px; font-weight:850; cursor:pointer; transition:.2s;
                box-shadow:0 8px 25px rgba(163,230,53,.12);
            }
            .primary-btn:hover { filter:brightness(1.08); transform:translateY(-1px); }
            .primary-btn:disabled { opacity:.55; cursor:wait; transform:none; }
            .error { display:none; margin-top:12px; color:#FB7185; font-size:12px; line-height:1.5; }

            .empty-state {
                min-height:380px; display:flex; flex-direction:column; align-items:center;
                justify-content:center; text-align:center; padding:20px;
                border:1px dashed var(--border); border-radius:16px; background:var(--panel-soft);
            }
            .empty-icon {
                width:62px; height:62px; display:grid; place-items:center;
                border-radius:19px; background:var(--field); color:var(--cyan);
                font-size:27px; margin-bottom:17px;
            }
            .empty-state h3 { margin:0; font-size:15px; }
            .empty-state p { margin:8px 0 0; max-width:250px; color:var(--muted); font-size:12px; line-height:1.6; }

            #resultContent { display:none; }
            .result-top {
                display:flex; align-items:flex-start; justify-content:space-between;
                gap:12px; padding:15px; border-radius:15px;
                background:var(--panel-soft); border:1px solid var(--border);
                margin-bottom:18px;
            }
            .result-label { color:var(--muted); font-size:10px; text-transform:uppercase; letter-spacing:.12em; font-weight:800; }
            #breedText { font-size:clamp(22px,3vw,29px); font-weight:850; letter-spacing:-.8px; margin-top:7px; color:var(--lime); overflow-wrap:anywhere; }
            #speciesText { color:var(--cyan); font-size:12px; margin-top:7px; }
            .result-chip { color:var(--lime); border:1px solid rgba(163,230,53,.25); background:rgba(163,230,53,.07); border-radius:999px; padding:6px 9px; white-space:nowrap; font-size:10px; font-weight:800; }

            .metric { margin:17px 0; }
            .metric-row { display:flex; justify-content:space-between; gap:10px; font-size:12px; margin-bottom:9px; }
            .metric-row span:first-child { color:var(--muted); }
            .metric-row strong { color:var(--text); }
            .bar-track { width:100%; height:9px; border-radius:99px; background:var(--track); overflow:hidden; }
            .bar-fill {
                height:100%; width:0%; border-radius:99px;
                background:linear-gradient(90deg,var(--cyan),var(--lime));
                transition:width 1.1s cubic-bezier(.2,.75,.25,1);
                box-shadow:0 0 13px rgba(163,230,53,.2);
            }
            .actions { display:flex; gap:9px; margin-top:20px; }
            .secondary-btn {
                flex:1; border:1px solid var(--border); background:var(--field);
                color:var(--text); padding:11px 12px; border-radius:11px;
                font-size:12px; font-weight:750; cursor:pointer; transition:.2s;
            }
            .secondary-btn:hover { border-color:var(--cyan); }

            .info-grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:18px; }
            .info-card {
                background:var(--panel); border:1px solid var(--border);
                border-radius:19px; padding:22px; box-shadow:0 14px 40px var(--shadow);
            }
            .info-card h2 { margin:0 0 13px; font-size:15px; font-weight:850; }
            .info-card p, .info-card li { color:var(--muted); font-size:12px; line-height:1.75; }
            .info-card ol { padding-left:18px; margin:0; }
            .info-card li { padding-left:3px; margin:5px 0; }
            .spec-list { display:grid; gap:10px; }
            .spec-row { display:flex; justify-content:space-between; gap:12px; border-bottom:1px solid var(--border); padding-bottom:9px; font-size:12px; }
            .spec-row span { color:var(--muted); }
            .spec-row strong { text-align:right; font-weight:750; }
            .footnote { color:var(--muted); font-size:11px; line-height:1.6; margin-top:12px; }

            @media (max-width:760px) {
                .shell { width:min(100% - 26px,560px); padding-top:18px; }
                .topbar { margin-bottom:28px; }
                .workspace { grid-template-columns:1fr; }
                .empty-state { min-height:230px; }
                .info-grid { grid-template-columns:1fr; }
                .panel { padding:17px; }
            }
            @media (max-width:390px) {
                .brand-sub { display:none; }
                .theme-btn { padding:9px 10px; font-size:11px; }
                .actions { flex-direction:column; }
            }
        </style>
    </head>

    <body>
        <main class="shell">
            <header class="topbar">
                <div class="brand">
                    <div class="brand-mark">B</div>
                    <div>
                        <div class="brand-name">BreedVision AI</div>
                        <div class="brand-sub">Intelligent breed recognition</div>
                    </div>
                </div>
                <button class="theme-btn" id="themeToggle" onclick="toggleTheme()">☀ Light mode</button>
            </header>

            <section class="hero">
                <div class="eyebrow">AI-powered classification</div>
                <h1>Know the breed.<br>Understand the animal.</h1>
                <p>Upload an animal image and let BreedVision analyze it using trained deep-learning models.</p>
            </section>

            <section class="workspace">
                <div class="panel">
                    <div class="panel-heading">
                        <div>
                            <div class="panel-title">Image analysis</div>
                            <div class="panel-hint">Choose an animal and upload a clear photo.</div>
                        </div>
                        <span class="step-tag">STEP 01</span>
                    </div>

                    <label for="animalType">Animal category</label>
                    <select id="animalType">
                        <option value="cattle">Cattle</option>
                        <option value="buffalo">Buffalo</option>
                        <option value="dog">Dog</option>
                        <option value="cat">Cat</option>
                    </select>

                    <label for="imageInput">Upload image</label>
                    <div class="drop-zone" id="imageDropZone">
                    <input type="file" id="imageInput" name="file" accept="image/*,.jpg,.jpeg,.png,.webp,.bmp" onchange="loadSelectedImage(this.files && this.files[0])">

                        <div class="upload-help">Choose a JPG, PNG or WEBP image, or drag it into this area.</div>
                        <label for="cameraInput" style="margin-top:12px;">Or capture with camera</label>
                        <input type="file" id="cameraInput" accept="image/*" capture="environment" onchange="loadSelectedImage(this.files && this.files[0])">
                        <div class="preview-wrap" id="previewWrap">
                            <div class="preview-placeholder" id="previewPlaceholder">
                                <span>⌁</span>
                                Your selected image preview will appear here
                            </div>
                            <img id="previewImg" alt="Selected animal preview" style="display:none;max-width:100%;max-height:290px;object-fit:contain;">
                        </div>
                        <p class="footnote" id="previewStatus" aria-live="polite">No image selected.</p>
                    </div>

                    <button class="primary-btn" id="analyzeButton" onclick="analyze()">Analyze image&nbsp; →</button>
                    <div class="loading" id="loadingState" role="status"><span class="spinner"></span><span>Analyzing image… this may take a few seconds.</span></div>
                    <p class="error" id="errorText" role="alert"></p>
                </div>

                <div class="panel">
                    <div class="panel-heading">
                        <div>
                            <div class="panel-title">Analysis results</div>
                            <div class="panel-hint">Your model prediction will appear here.</div>
                        </div>
                        <span class="step-tag">STEP 02</span>
                    </div>

                    <div class="empty-state" id="emptyState">
                        <div class="empty-icon">✳</div>
                        <h3>Waiting for an image</h3>
                        <p>Choose an animal, upload its image, and select Analyze to see the predicted breed.</p>
                    </div>

                    <div id="resultContent">
                        <div class="result-top">
                            <div>
                                <div class="result-label">Predicted breed</div>
                                <div id="breedText"></div>
                                <div id="speciesText"></div>
                            </div>
                            <span class="result-chip">AI RESULT</span>
                        </div>

                        <div class="metric">
                            <div class="metric-row">
                                <span>Breed confidence</span>
                                <strong id="confText">—</strong>
                            </div>
                            <div class="bar-track">
                                <div class="bar-fill" id="breedBar"></div>
                            </div>
                        </div>

                        <div class="metric" id="speciesMetric">
                            <div class="metric-row">
                                <span>Species confidence</span>
                                <strong id="speciesConfText">—</strong>
                            </div>
                            <div class="bar-track">
                                <div class="bar-fill" id="speciesBar"></div>
                            </div>
                        </div>

                        <div class="warning" id="warningBox" role="status"></div>
                        <div class="top3" id="top3Box">
                            <h3>Top 3 breed predictions</h3>
                            <div id="top3List"></div>
                        </div>
                        <div class="heatmap-wrap" id="heatmapWrap">
                            <h3 style="font-size:12px;margin:0 0 9px;">Grad-CAM visual explanation</h3>
                            <img id="heatmapImg" alt="Grad-CAM heatmap overlay">
                            <p>Highlighted regions indicate image areas that influenced this prediction. This is an explanation aid, not proof that the model reasoned correctly.</p>
                        </div>
                        <div class="actions">
                            <button class="secondary-btn" onclick="copyResult()">Copy result</button>
                            <button class="secondary-btn" onclick="shareResult()">Share result</button>
                            <button class="secondary-btn" onclick="sendFeedback(true)">Was this correct? Yes</button>
                            <button class="secondary-btn" onclick="sendFeedback(false)">No, report mistake</button>
                        </div>
                        <p class="footnote" id="actionMessage" aria-live="polite"></p>
                    </div>
                </div>
            </section>

            <section class="panel product-tools" style="margin-top:22px;">
                <div class="panel-heading">
                    <div><div class="panel-title">BreedVision tools</div><div class="panel-hint">History, batch analysis, comparison and feedback.</div></div>
                </div>
                <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:end;">
                    <div style="min-width:150px;flex:1;">
                        <label for="languageSelect">Language / भाषा</label>
                        <select id="languageSelect" onchange="setLanguage(this.value)">
                            <option value="en">English</option><option value="hi">हिन्दी</option>
                        </select>
                    </div>
                    <div style="min-width:220px;flex:2;">
                        <label for="batchInput">Batch upload (multiple images)</label>
                        <input id="batchInput" type="file" accept="image/*" multiple>
                    </div>
                    <button class="secondary-btn" onclick="runBatch()">Analyze batch &amp; export CSV</button>
                    <button class="secondary-btn" onclick="downloadHistory()">Export history CSV</button>
                    <button class="secondary-btn" onclick="clearHistory()">Clear history</button>
                </div>
                <div id="batchStatus" class="footnote" aria-live="polite"></div>
                <div class="top3"><h3>Recent prediction history</h3><div id="historyList" class="footnote">No saved predictions yet.</div></div>
            </section>

            <section class="panel product-tools" style="margin-top:18px;">
                <div class="panel-heading">
                    <div><div class="panel-title">Compare two animals</div><div class="panel-hint">Run two images through the selected model and compare the results.</div></div>
                </div>
                <div class="workspace" style="margin:0;">
                    <div><label for="compareA">Animal image A</label><input id="compareA" type="file" accept="image/*"></div>
                    <div><label for="compareB">Animal image B</label><input id="compareB" type="file" accept="image/*"></div>
                </div>
                <button class="secondary-btn" style="margin-top:14px;" onclick="compareAnimals()">Compare predictions</button>
                <div id="compareResults" class="workspace" style="margin-top:14px;"></div>
            </section>

            <section class="info-grid">
                <article class="info-card">
                    <h2>How it works</h2>
                    <ol>
                        <li><strong>Choose an animal:</strong> select cattle, buffalo, dog, or cat.</li>
                        <li><strong>Upload a photo:</strong> use a clear image where the animal is visible.</li>
                        <li><strong>AI analysis:</strong> the selected EfficientNet model extracts image features and predicts a class.</li>
                        <li><strong>View the result:</strong> review the predicted breed and model confidence scores.</li>
                    </ol>
                </article>

                <article class="info-card">
                    <h2>Model details</h2>
                    <div class="spec-list">
                        <div class="spec-row"><span>Backbone</span><strong>EfficientNet-B0</strong></div>
                        <div class="spec-row"><span>Cattle / buffalo</span><strong>Dual-head classifier</strong></div>
                        <div class="spec-row"><span>Dog classifier</span><strong>120 classes</strong></div>
                         <div class="spec-row"><span>Cat classifier</span><strong>12 breeds</strong></div>
                        <div class="spec-row"><span>Dog test accuracy</span><strong>80.94%</strong></div>
                        <div class="spec-row"><span>Dog validation accuracy</span><strong>80.60%</strong></div>
                        <div class="spec-row"><span>Cat test accuracy</span><strong>92.50%</strong></div>
                         <div class="spec-row"><span>Cat validation accuracy</span><strong>94.44%</strong></div>
                         <div class="spec-row"><span>Supported selections</span><strong>Cattle · Buffalo · Dog · Cat</strong></div>
                    </div>
                    <p class="footnote">Dog accuracy is from the held-out Stanford Dogs test split. Cat accuracy is from the local Oxford-IIIT Pet cat breed splits. Cattle/buffalo accuracy has not been independently verified here. Confidence is not a guarantee. The cattle/buffalo model has an “Other” species class; the dog and cat models do not have dedicated unknown-animal classes.</p>
                </article>
            </section>
        </main>

        <script>
            let latestResult = null;

            let selectedImageFile = null;

            function loadSelectedImage(file) {
                const img = document.getElementById("previewImg");
                const placeholder = document.getElementById("previewPlaceholder");
                const status = document.getElementById("previewStatus");
                if (!img || !placeholder || !status) {
                    console.error("BreedVision preview elements are missing from the page.");
                    return;
                }

                hideError();
                if (!file) {
                    selectedImageFile = null;
                    img.removeAttribute("src");
                    img.style.display = "none";
                    placeholder.style.display = "flex";
                    status.textContent = "No image selected.";
                    return;
                }

                if (!file.type || !file.type.toLowerCase().startsWith("image/")) {
                    selectedImageFile = null;
                    showError("This file is not an image. Please choose a JPG, PNG or WEBP file.");
                    status.textContent = "Unsupported file type.";
                    return;
                }
                if (file.size > 12 * 1024 * 1024) {
                    selectedImageFile = null;
                    showError("Image is larger than 12 MB. Please choose a smaller image.");
                    status.textContent = "Image is too large.";
                    return;
                }

                selectedImageFile = file;
                status.textContent = "Selected: " + file.name + ". Loading preview…";
                const reader = new FileReader();

                reader.onload = function () {
                    if (typeof reader.result !== "string") {
                        showError("Could not read the selected image.");
                        status.textContent = "Preview failed.";
                        return;
                    }
                    img.onload = function () {
                        img.style.display = "block";
                        placeholder.style.display = "none";
                        status.textContent = "Image loaded: " + file.name;
                        hideResult();
                    };
                    img.onerror = function () {
                        img.style.display = "none";
                        placeholder.style.display = "flex";
                        status.textContent = "The selected file could not be previewed.";
                        showError("The browser cannot display this image. Try converting it to JPG or PNG.");
                    };
                    img.src = reader.result;
                };

                reader.onerror = function () {
                    showError("Your browser could not read this file. Try selecting it again.");
                    status.textContent = "File reading failed.";
                };
                reader.readAsDataURL(file);
            }

            // Expose the preview handler for the file input's inline onchange.
            window.loadSelectedImage = loadSelectedImage;

            function setSelectedFile(file) {
                const input = document.getElementById("imageInput");
                try {
                    const transfer = new DataTransfer();
                    transfer.items.add(file);
                    input.files = transfer.files;
                } catch (_) {
                    // Preview can still work from the dropped File object.
                }
                loadSelectedImage(file);
            }

            function preview(event) {
                const input = event && event.target ? event.target : document.getElementById("imageInput");
                loadSelectedImage(input && input.files ? input.files[0] : null);
            }

            function useCamera(event) {
                const input = event && event.target ? event.target : document.getElementById("cameraInput");
                const file = input && input.files ? input.files[0] : null;
                if (file) setSelectedFile(file);
            }

            function showError(message) {
                const el = document.getElementById("errorText");
                el.textContent = message;
                el.style.display = "block";
            }

            function hideError() {
                document.getElementById("errorText").style.display = "none";
            }

            function hideResult() {
                document.getElementById("resultContent").style.display = "none";
                document.getElementById("emptyState").style.display = "flex";
                document.getElementById("breedBar").style.width = "0%";
                document.getElementById("speciesBar").style.width = "0%";
                document.getElementById("warningBox").style.display = "none";
                document.getElementById("heatmapWrap").style.display = "none";
                latestResult = null;
            }

            function percentValue(value) {
                const parsed = Number.parseFloat(String(value).replace("%", ""));
                if (!Number.isFinite(parsed)) return 0;
                return Math.max(0, Math.min(100, parsed));
            }

            function renderTop3(items) {
                const list = document.getElementById("top3List");
                list.innerHTML = "";
                (items || []).forEach((item, index) => {
                    const wrapper = document.createElement("div");
                    wrapper.className = "top-item";
                    const head = document.createElement("div");
                    head.className = "top-item-head";
                    const name = document.createElement("span");
                    name.textContent = (index + 1) + ". " + item.breed;
                    const score = document.createElement("strong");
                    score.textContent = item.confidence;
                    head.append(name, score);
                    const track = document.createElement("div");
                    track.className = "bar-track";
                    const fill = document.createElement("div");
                    fill.className = "bar-fill";
                    track.appendChild(fill);
                    wrapper.append(head, track);
                    list.appendChild(wrapper);
                    requestAnimationFrame(() => fill.style.width = percentValue(item.confidence) + "%");
                });
            }

            async function analyze() {
                const input = document.getElementById("imageInput");
                const button = document.getElementById("analyzeButton");
                const loading = document.getElementById("loadingState");
                hideError();
                const fileToUpload = selectedImageFile || (input.files && input.files[0]);
                if (!fileToUpload) {
                    showError("Please select or capture an image first.");
                    return;
                }

                const formData = new FormData();
                formData.append("file", fileToUpload, fileToUpload.name);
                formData.append("animal_type", document.getElementById("animalType").value);

                button.disabled = true;
                button.textContent = "Analyzing…";
                loading.style.display = "flex";
                hideResult();

                try {
                    const response = await fetch("/predict", { method: "POST", body: formData });
                    const responseText = await response.text();
                    let data;
                    try { data = JSON.parse(responseText); }
                    catch (_) { throw new Error("Server returned an unexpected response. Check the PowerShell window running FastAPI."); }
                    if (!response.ok) throw new Error(data.detail || "Image analysis failed.");

                    latestResult = data;
                    saveHistory({time:new Date().toISOString(), animal:data.species, breed:data.breed,
                        confidence:data.breed_confidence, top3:data.top3 || [], warning:data.warning || ""});
                    document.getElementById("breedText").textContent = data.breed;
                    document.getElementById("speciesText").textContent = "Animal: " + data.species;
                    document.getElementById("confText").textContent = data.breed_confidence;
                    document.getElementById("breedBar").style.width = percentValue(data.breed_confidence) + "%";

                    const speciesMetric = document.getElementById("speciesMetric");
                    if (data.species_confidence) {
                        speciesMetric.style.display = "block";
                        document.getElementById("speciesConfText").textContent = data.species_confidence;
                        document.getElementById("speciesBar").style.width = percentValue(data.species_confidence) + "%";
                    } else {
                        speciesMetric.style.display = "none";
                    }

                    renderTop3(data.top3 || []);
                    const warning = document.getElementById("warningBox");
                    if (data.warning) {
                        warning.textContent = data.warning;
                        warning.style.display = "block";
                    } else {
                        warning.style.display = "none";
                    }
                    const heatmapWrap = document.getElementById("heatmapWrap");
                    const heatmapImg = document.getElementById("heatmapImg");
                    if (data.gradcam) {
                        heatmapImg.src = "data:image/png;base64," + data.gradcam;
                        heatmapWrap.style.display = "block";
                    } else {
                        heatmapImg.removeAttribute("src");
                        heatmapWrap.style.display = "none";
                    }

                    document.getElementById("emptyState").style.display = "none";
                    document.getElementById("resultContent").style.display = "block";
                    document.getElementById("actionMessage").textContent = "";
                } catch (error) {
                    showError(error.message || "Something went wrong while analyzing this image.");
                } finally {
                    loading.style.display = "none";
                    button.disabled = false;
                    button.textContent = "Analyze image  →";
                }
            }

            window.addEventListener("error", function (event) {
                const status = document.getElementById("previewStatus");
                if (status) status.textContent = "Page script error: " + (event.message || "unknown JavaScript error");
            });

            function wireUploadControls() {
                const mainInput = document.getElementById("imageInput");
                const cameraInput = document.getElementById("cameraInput");
                const dropZone = document.getElementById("imageDropZone");

                if (mainInput) mainInput.addEventListener("change", preview);
                if (cameraInput) cameraInput.addEventListener("change", useCamera);

                if (dropZone) {
                    ["dragenter", "dragover"].forEach(type => dropZone.addEventListener(type, event => {
                        event.preventDefault();
                        dropZone.classList.add("dragover");
                    }));
                    ["dragleave", "drop"].forEach(type => dropZone.addEventListener(type, event => {
                        event.preventDefault();
                        dropZone.classList.remove("dragover");
                    }));
                    dropZone.addEventListener("drop", event => {
                        const file = event.dataTransfer && event.dataTransfer.files
                            ? event.dataTransfer.files[0] : null;
                        if (file) setSelectedFile(file);
                    });
                }
            }
            if (document.readyState === "loading") {
                document.addEventListener("DOMContentLoaded", wireUploadControls);
            } else {
                wireUploadControls();
            }

            function resultText() {
                if (!latestResult) return "";
                return [
                    "BreedVision AI result",
                    "Animal: " + latestResult.species,
                    "Predicted breed: " + latestResult.breed,
                    "Breed confidence: " + latestResult.breed_confidence,
                    latestResult.species_confidence
                        ? "Species confidence: " + latestResult.species_confidence
                        : "",
                    "Top predictions: " + (latestResult.top3 || []).map(x => x.breed + " (" + x.confidence + ")").join(", "),
                    latestResult.warning || ""
                ].filter(Boolean).join("\\n");
            }

            async function copyResult() {
                if (!latestResult) return;
                const message = document.getElementById("actionMessage");
                try {
                    await navigator.clipboard.writeText(resultText());
                    message.textContent = "Result copied to clipboard.";
                } catch (error) {
                    message.textContent = "Clipboard access is unavailable in this browser.";
                }
            }

            async function shareResult() {
                if (!latestResult) return;
                const message = document.getElementById("actionMessage");
                const shareData = {
                    title: "BreedVision AI result",
                    text: resultText()
                };

                if (navigator.share) {
                    try {
                        await navigator.share(shareData);
                        message.textContent = "Share sheet opened.";
                    } catch (error) {
                        if (error.name !== "AbortError") {
                            message.textContent = "Sharing was not completed.";
                        }
                    }
                } else {
                    try {
                        await navigator.clipboard.writeText(resultText());
                        message.textContent = "Sharing is not supported here; result copied instead.";
                    } catch (error) {
                        message.textContent = "Sharing is not supported in this browser.";
                    }
                }
            }


            const HISTORY_KEY = "breedvision_prediction_history_v1";
            function getHistory() {
                try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); }
                catch (_) { return []; }
            }
            function saveHistory(item) {
                const history = getHistory();
                history.unshift(item);
                try { localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, 50))); }
                catch (_) { /* Prediction still works when browser storage is unavailable. */ }
                renderHistory();
            }
            function renderHistory() {
                const host = document.getElementById("historyList");
                const items = getHistory();
                host.innerHTML = "";
                if (!items.length) { host.textContent = "No saved predictions yet."; return; }
                items.slice(0, 10).forEach(item => {
                    const row = document.createElement("div");
                    row.style.cssText = "padding:8px 0;border-bottom:1px solid var(--border);";
                    row.textContent = `${new Date(item.time).toLocaleString()} · ${item.animal} · ${item.breed} (${item.confidence})`;
                    host.appendChild(row);
                });
            }
            function csvEscape(value) {
                return '"' + String(value ?? "").replace(/"/g, '""') + '"';
            }
            function exportCSV(items, filename) {
                const rows = [["Date","Animal","Breed","Confidence","Top 3","Warning"]];
                items.forEach(x => rows.push([x.time, x.animal || x.species, x.breed, x.confidence || x.breed_confidence,
                    (x.top3 || []).map(y => `${y.breed} (${y.confidence})`).join(" | "), x.warning || ""]));
                const csv = rows.map(row => row.map(csvEscape).join(",")).join("\\r\\n");
                const url = URL.createObjectURL(new Blob(["\ufeff" + csv], {type:"text/csv;charset=utf-8"}));
                const a = document.createElement("a"); a.href = url; a.download = filename; a.click();
                URL.revokeObjectURL(url);
            }
            function downloadHistory() { exportCSV(getHistory(), "breedvision-history.csv"); }
            function clearHistory() {
                if (!confirm("Clear saved prediction history from this browser?")) return;
                localStorage.removeItem(HISTORY_KEY); renderHistory();
            }
            async function requestPrediction(file, animal) {
                const fd = new FormData(); fd.append("file", file); fd.append("animal_type", animal);
                const response = await fetch("/predict", {method:"POST", body:fd});
                const data = await response.json();
                if (!response.ok) throw new Error(data.detail || "Prediction failed");
                return data;
            }
            async function runBatch() {
                const files = Array.from(document.getElementById("batchInput").files || []);
                const animal = document.getElementById("animalType").value;
                const status = document.getElementById("batchStatus");
                if (!files.length) { status.textContent = "Choose at least one image."; return; }
                const results = [];
                status.textContent = `Analyzing ${files.length} image(s)…`;
                for (let i=0; i<files.length; i++) {
                    try {
                        const data = await requestPrediction(files[i], animal);
                        const item = {time:new Date().toISOString(), animal:data.species, breed:data.breed,
                            confidence:data.breed_confidence, top3:data.top3 || [], warning:data.warning || ""};
                        results.push(item); saveHistory(item);
                        status.textContent = `Processed ${i+1} of ${files.length}…`;
                    } catch (err) {
                        results.push({time:new Date().toISOString(), animal, breed:"ERROR: "+err.message, confidence:"", top3:[], warning:""});
                    }
                }
                exportCSV(results, "breedvision-batch-results.csv");
                status.textContent = `Finished: ${results.length} image(s). CSV export started.`;
            }
            async function compareAnimals() {
                const a = document.getElementById("compareA").files[0];
                const b = document.getElementById("compareB").files[0];
                const host = document.getElementById("compareResults");
                if (!a || !b) { host.textContent = "Please select both images."; return; }
                host.textContent = "Analyzing both images…";
                const animal = document.getElementById("animalType").value;
                try {
                    const [ra, rb] = await Promise.all([requestPrediction(a, animal), requestPrediction(b, animal)]);
                    host.innerHTML = "";
                    [ra, rb].forEach((r, i) => {
                        const card = document.createElement("div"); card.className = "info-card";
                        const heading = document.createElement("h2"); heading.textContent = "Animal " + (i ? "B" : "A");
                        const breed = document.createElement("p"); breed.textContent = r.breed;
                        const species = document.createElement("p"); species.textContent = r.species;
                        const confidence = document.createElement("p"); confidence.textContent = "Confidence: " + r.breed_confidence;
                        card.append(heading, breed, species, confidence); host.appendChild(card);
                    });
                } catch (err) { host.textContent = err.message; }
            }
            async function sendFeedback(correct) {
                if (!latestResult) return;
                let actual_breed = "";
                if (!correct) {
                    actual_breed = prompt("What is the correct breed? (This helps review mistakes)");
                    if (actual_breed === null) return;
                    actual_breed = actual_breed.trim();
                    if (!actual_breed) {
                        document.getElementById("actionMessage").textContent = "Please enter the correct breed to report a mistake.";
                        return;
                    }
                }
                const payload = {correct, actual_breed, animal_type:document.getElementById("animalType").value,
                    predicted_species:latestResult.species, predicted_breed:latestResult.breed,
                    confidence:latestResult.breed_confidence, top3:latestResult.top3 || []};
                try {
                    const response = await fetch("/feedback", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
                    const data = await response.json();
                    document.getElementById("actionMessage").textContent = data.message || "Feedback received.";
                } catch (_) { document.getElementById("actionMessage").textContent = "Could not submit feedback."; }
            }
            const translations = {
                en: {title:"Know the breed.", upload:"Upload image", analyze:"Analyze image →", result:"Analysis results", language:"Language / भाषा"},
                hi: {title:"नस्ल पहचानें।", upload:"तस्वीर अपलोड करें", analyze:"तस्वीर का विश्लेषण करें →", result:"विश्लेषण का परिणाम", language:"भाषा / Language"}
            };
            function setLanguage(lang) {
                const t = translations[lang] || translations.en;
                const h1 = document.querySelector("h1"); if (h1) h1.innerHTML = lang === "hi" ? "नस्ल पहचानें।<br>पशु को समझें।" : "Know the breed.<br>Understand the animal.";
                const upload = document.querySelector('label[for="imageInput"]'); if (upload) upload.textContent = t.upload;
                const analyzeButton = document.getElementById("analyzeButton"); if (analyzeButton) analyzeButton.textContent = t.analyze;
                const panels = document.querySelectorAll(".panel-title"); if (panels[1]) panels[1].textContent = t.result;
                document.documentElement.lang = lang;
            }
            renderHistory();

            function toggleTheme() {
                const isLight = document.body.classList.toggle("light");
                const button = document.getElementById("themeToggle");
                button.textContent = isLight ? "☾ Dark mode" : "☀ Light mode";
                document.querySelector('meta[name="theme-color"]').content =
                    isLight ? "#F3F6FA" : "#05070D";
            }
        </script>
    </body>
    </html>
    """


# ---------------- PREDICTION ENDPOINT ----------------

# ---------------- GRAD-CAM HELPER ----------------

def make_gradcam(model, tensor, target_layer, forward_fn, original_image):
    """Create a Grad-CAM overlay for the selected class."""
    activations = []
    gradients = []

    def save_activation(_module, _inputs, output):
        activations.append(output)

    def save_gradient(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(save_activation)
    backward_handle = target_layer.register_full_backward_hook(save_gradient)

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            input_tensor = tensor.detach().clone().requires_grad_(True)
            output = forward_fn(input_tensor)
            class_index = int(output.argmax(dim=1).item())
            score = output[0, class_index]
            score.backward()

        feature_map = activations[0].detach()
        gradient_map = gradients[0].detach()
        weights = gradient_map.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * feature_map).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam -= cam.min()
        cam /= cam.max().clamp_min(1e-8)
        heat = (cam.cpu().numpy() * 255).astype("uint8")

        import numpy as np
        import base64
        from PIL import Image as PILImage
        from PIL import ImageOps

        heat_img = PILImage.fromarray(heat).resize(original_image.size)
        colored = np.array(ImageOps.colorize(heat_img, black="#07111F", white="#FF3B30"))
        original = np.array(original_image.convert("RGB"))
        overlay = (0.58 * original + 0.42 * colored).clip(0, 255).astype("uint8")
        output_image = PILImage.fromarray(overlay)
        buffer = io.BytesIO()
        output_image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    finally:
        forward_handle.remove()
        backward_handle.remove()


def top_predictions(probabilities, labels, limit=3):
    count = min(limit, len(labels))
    values, indices = torch.topk(probabilities, k=count)
    results = []
    for value, index in zip(values.tolist(), indices.tolist()):
        results.append({
            "breed": str(labels[index]),
            "confidence": f"{value * 100:.2f}%"
        })
    return results


# ---------------- PREDICTION ENDPOINT ----------------

@app.post("/feedback")
async def submit_feedback(payload: dict):
    """Append prediction feedback for later review; uploaded images are not stored."""
    import json
    from datetime import datetime, timezone
    feedback_path = os.path.join(os.path.dirname(__file__), "feedback_log.jsonl")
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "correct": bool(payload.get("correct", False)),
        "animal_type": str(payload.get("animal_type", ""))[:30],
        "predicted_species": str(payload.get("predicted_species", ""))[:80],
        "predicted_breed": str(payload.get("predicted_breed", ""))[:120],
        "actual_breed": str(payload.get("actual_breed", ""))[:120],
        "confidence": str(payload.get("confidence", ""))[:20],
        "top3": payload.get("top3", [])[:3] if isinstance(payload.get("top3", []), list) else []
    }
    with open(feedback_path, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=False) + "\\n")
    return {"message": "Thank you. Feedback saved for review."}


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    animal_type: str = Form(...)
):
    if animal_type not in ["cattle", "buffalo", "dog", "cat"]:
        raise HTTPException(status_code=400, detail="Unsupported animal category.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image.")

    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(image_bytes) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 12 MB.")

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        if animal_type == "dog":
            tensor = dog_transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = dog_model(tensor)
                probabilities = F.softmax(outputs, dim=1)[0]
            breed_idx = int(probabilities.argmax().item())
            confidence = float(probabilities[breed_idx].item())
            raw_breed = dog_idx_to_class[breed_idx]
            breed_name = raw_breed.split("-", 1)[-1].replace("_", " ").title()

            # The dog model has no non-dog/unknown output class. This threshold
            # flags uncertainty; it is not a definitive out-of-distribution detector.
            warning = None
            if confidence < 0.35:
                warning = "Low confidence: this image may not clearly show a dog, or the breed may be outside the model's training classes. Try a clearer photo. This model cannot reliably reject every non-dog image."

            top3 = top_predictions(probabilities, [dog_idx_to_class[i].split("-", 1)[-1].replace("_", " ").title() for i in range(NUM_DOG_CLASSES)])
            try:
                gradcam = make_gradcam(
                    dog_model, tensor, dog_model.model.features[-1],
                    lambda x: dog_model(x), image
                )
            except Exception as cam_error:
                print("Grad-CAM unavailable:", cam_error)
                gradcam = None

            return {
                "species": "Dog",
                "breed": breed_name,
                "breed_confidence": f"{confidence * 100:.2f}%",
                "top3": top3,
                "warning": warning,
                "gradcam": gradcam
            }

        if animal_type == "cat":
            tensor = dog_transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = cat_model(tensor)
                probabilities = F.softmax(outputs, dim=1)[0]

            breed_idx = int(probabilities.argmax().item())
            confidence = float(probabilities[breed_idx].item())
            breed_name = cat_classes[breed_idx].replace("_", " ").title()

            warning = None
            if confidence < 0.35:
                warning = (
                    "Low confidence: this image may not clearly show a cat, "
                    "or the breed may be outside the model's training classes. "
                    "Try a clearer photo. This model cannot reliably reject every non-cat image."
                )

            top3 = top_predictions(
                probabilities,
                [name.replace("_", " ").title() for name in cat_classes]
            )

            try:
                gradcam = make_gradcam(
                    cat_model, tensor, cat_model.model.features[-1],
                    lambda x: cat_model(x), image
                )
            except Exception as cam_error:
                print("Cat Grad-CAM unavailable:", cam_error)
                gradcam = None

            return {
                "species": "Cat",
                "breed": breed_name,
                "breed_confidence": f"{confidence * 100:.2f}%",
                "top3": top3,
                "warning": warning,
                "gradcam": gradcam
            }

        tensor = transform(image).unsqueeze(0).to(cattle_device)
        with torch.no_grad():
            species_logits, breed_logits = cattle_model(tensor)
            species_probs = F.softmax(species_logits, dim=1)[0]
            breed_probs = F.softmax(breed_logits, dim=1)[0]

        species_idx = int(species_probs.argmax().item())
        breed_idx = int(breed_probs.argmax().item())
        species_conf = float(species_probs[species_idx].item())
        breed_conf = float(breed_probs[breed_idx].item())
        predicted_species = SPECIES_CLASSES[species_idx]

        # The existing species head has an explicit "Other" class, so reject
        # that output and reject a cattle/buffalo selection mismatch.
        if predicted_species == "Other":
            raise HTTPException(
                status_code=422,
                detail="This image was not classified as cattle or buffalo. Please upload a clear cattle/buffalo image."
            )
        if animal_type == "cattle" and predicted_species != "Cattle":
            raise HTTPException(status_code=422, detail="The selected category is Cattle, but the model predicts Buffalo. Please select Buffalo or upload a cattle image.")
        if animal_type == "buffalo" and predicted_species != "Buffalo":
            raise HTTPException(status_code=422, detail="The selected category is Buffalo, but the model predicts Cattle. Please select Cattle or upload a buffalo image.")

        warning = None
        if species_conf < 0.60 or breed_conf < 0.35:
            warning = "Low confidence: the prediction is uncertain. Use a clearer image showing the whole animal, and verify the result manually."

        top3 = top_predictions(breed_probs, BREED_CLASSES)
        try:
            gradcam = make_gradcam(
                cattle_model, tensor, cattle_model.backbone.features[-1],
                lambda x: cattle_model(x)[1], image
            )
        except Exception as cam_error:
            print("Grad-CAM unavailable:", cam_error)
            gradcam = None

        return {
            "species": predicted_species,
            "species_confidence": f"{species_conf * 100:.2f}%",
            "breed": BREED_CLASSES[breed_idx],
            "breed_confidence": f"{breed_conf * 100:.2f}%",
            "top3": top3,
            "warning": warning,
            "gradcam": gradcam
        }

    except HTTPException:
        raise
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable image.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {str(e)}")


# ---------------- START SERVER ----------------

if __name__ == "__main__":

    import uvicorn
    print("Running file:", os.path.abspath(__file__))

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
