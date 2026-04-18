"""
ANPR Web Application
Flask server for Automatic Number Plate Recognition
Supports image and video upload with labeled output
"""

import os
import re
import cv2
import uuid
import torch
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template_string
from werkzeug.utils import secure_filename
from collections import defaultdict, deque

# ============================================================
# CONFIG
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), "saved_models/license_plate_best.pt")
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
CONF_THRESH = 0.30

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
PLATE_REGEX = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# LOAD MODEL
# ============================================================
USE_GPU = torch.cuda.is_available()
print(f"GPU Available: {USE_GPU}")

from ultralytics import YOLO
model = YOLO(MODEL_PATH)

import easyocr
reader = easyocr.Reader(['en'], gpu=USE_GPU)

plate_pattern = re.compile(PLATE_REGEX)

# ============================================================
# OCR HELPERS
# ============================================================
def clean_text(text):
    text = text.upper().replace(" ", "").replace("-", "").replace(".", "")
    return text.strip()

def recognize_plate(crop):
    if crop.size == 0:
        return ""
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.resize(thresh, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        result = reader.readtext(
            thresh, detail=0, paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        if result:
            txt = clean_text(result[0])
            if plate_pattern.match(txt):
                return txt
            if 6 <= len(txt) <= 12:
                return txt
    except Exception as e:
        print("OCR Error:", e)
    return ""

def draw_label(img, text, x1, y1, x2, y2):
    # Draw green bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 80), 3)
    if not text:
        return

    label = f" {text} "
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    # Label background
    label_y = max(th + 10, y1 - 5)
    cv2.rectangle(img, (x1, label_y - th - 8), (x1 + tw + 4, label_y + baseline), (0, 220, 80), -1)

    # Black shadow
    cv2.putText(img, label, (x1 + 2, label_y - 2), font, font_scale, (0, 0, 0), thickness + 2)
    # White text
    cv2.putText(img, label, (x1 + 2, label_y - 2), font, font_scale, (10, 10, 10), thickness)

def annotate_frame(frame, is_video=False, plate_history=None, plate_final=None):
    detected_plates = []
    results = model(frame, verbose=False)
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESH:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]
            text = recognize_plate(crop)

            if is_video and plate_history is not None:
                box_id = f"{x1//20}_{y1//20}_{x2//20}_{y2//20}"
                if text:
                    plate_history[box_id].append(text)
                if plate_history[box_id]:
                    text = max(set(plate_history[box_id]), key=plate_history[box_id].count)
                    plate_final[box_id] = text
                else:
                    text = plate_final.get(box_id, "")

            draw_label(frame, text, x1, y1, x2, y2)
            if text:
                detected_plates.append(text)

    return frame, list(dict.fromkeys(detected_plates))  # unique, ordered

# ============================================================
# FLASK APP
# ============================================================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>ANPR — Number Plate Recognition</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;700;800&display=swap" rel="stylesheet"/>
<style>
  :root {
    --bg: #0a0c10;
    --surface: #12161e;
    --surface2: #1a2030;
    --border: #1e2a40;
    --accent: #00e676;
    --accent2: #00b8d4;
    --accent3: #ff6d00;
    --text: #e0e8f0;
    --muted: #556070;
    --font-mono: 'Share Tech Mono', monospace;
    --font-main: 'Exo 2', sans-serif;
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: var(--font-main);
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    overflow-x: hidden;
    background-image:
      radial-gradient(ellipse 80% 50% at 20% 10%, rgba(0,230,118,0.05) 0%, transparent 60%),
      radial-gradient(ellipse 60% 40% at 80% 90%, rgba(0,184,212,0.04) 0%, transparent 60%);
  }

  /* GRID BACKGROUND */
  body::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(0,230,118,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,230,118,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
  }

  .wrapper { position: relative; z-index: 1; max-width: 900px; margin: 0 auto; padding: 40px 24px 80px; }

  /* HEADER */
  header { text-align: center; margin-bottom: 48px; }
  .logo-line {
    display: flex; align-items: center; justify-content: center; gap: 14px;
    margin-bottom: 12px;
  }
  .logo-badge {
    font-family: var(--font-mono);
    font-size: 11px;
    letter-spacing: 3px;
    color: var(--accent);
    border: 1px solid var(--accent);
    padding: 4px 10px;
    border-radius: 3px;
    animation: pulse-border 3s ease-in-out infinite;
  }
  @keyframes pulse-border {
    0%, 100% { box-shadow: 0 0 6px rgba(0,230,118,0.3); }
    50% { box-shadow: 0 0 18px rgba(0,230,118,0.6); }
  }
  h1 {
    font-size: clamp(2rem, 5vw, 3.2rem);
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #fff 30%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
  }
  .subtitle {
    font-size: 0.95rem;
    color: var(--muted);
    margin-top: 10px;
    letter-spacing: 0.5px;
  }

  /* UPLOAD ZONE */
  .upload-zone {
    border: 2px dashed var(--border);
    border-radius: 16px;
    padding: 52px 32px;
    text-align: center;
    cursor: pointer;
    background: var(--surface);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
  }
  .upload-zone::after {
    content: '';
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse 70% 60% at 50% 50%, rgba(0,230,118,0.04) 0%, transparent 70%);
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.3s;
  }
  .upload-zone:hover, .upload-zone.drag-over {
    border-color: var(--accent);
    background: var(--surface2);
  }
  .upload-zone:hover::after, .upload-zone.drag-over::after { opacity: 1; }

  .upload-icon {
    width: 64px; height: 64px;
    margin: 0 auto 20px;
    position: relative;
  }
  .upload-icon svg { width: 64px; height: 64px; }
  .upload-title { font-size: 1.25rem; font-weight: 700; margin-bottom: 8px; }
  .upload-sub { color: var(--muted); font-size: 0.88rem; line-height: 1.6; }
  .upload-types {
    display: flex; gap: 8px; justify-content: center; flex-wrap: wrap;
    margin-top: 20px;
  }
  .type-tag {
    font-family: var(--font-mono);
    font-size: 0.75rem;
    padding: 4px 10px;
    border-radius: 4px;
    background: var(--surface2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  #fileInput { display: none; }

  /* PREVIEW */
  #preview-section { margin-top: 32px; display: none; }
  .preview-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .preview-header {
    padding: 14px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--border);
    background: var(--surface2);
  }
  .preview-filename { font-size: 0.85rem; font-family: var(--font-mono); color: var(--accent2); }
  .preview-size { font-size: 0.8rem; color: var(--muted); }
  .preview-media { display: flex; justify-content: center; align-items: center; background: #000; min-height: 100px; max-height: 400px; overflow: hidden; }
  .preview-media img, .preview-media video { max-width: 100%; max-height: 400px; object-fit: contain; display: block; }

  /* BUTTON */
  .btn-run {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    width: 100%;
    margin-top: 20px;
    padding: 16px 24px;
    font-family: var(--font-main);
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 1px;
    color: #000;
    background: var(--accent);
    border: none;
    border-radius: 10px;
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
  }
  .btn-run:hover:not(:disabled) {
    background: #33ff99;
    box-shadow: 0 0 30px rgba(0,230,118,0.4);
    transform: translateY(-1px);
  }
  .btn-run:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

  /* PROGRESS */
  #progress-section { margin-top: 28px; display: none; }
  .progress-bar-wrap {
    height: 6px;
    background: var(--surface2);
    border-radius: 99px;
    overflow: hidden;
    margin-bottom: 14px;
  }
  .progress-bar-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    border-radius: 99px;
    transition: width 0.3s ease;
    animation: shimmer 1.5s infinite;
    background-size: 200% 100%;
  }
  @keyframes shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
  }
  .progress-label { font-family: var(--font-mono); font-size: 0.8rem; color: var(--muted); text-align: center; }

  /* RESULTS */
  #results-section { margin-top: 32px; display: none; }
  .section-label {
    font-family: var(--font-mono);
    font-size: 0.7rem;
    letter-spacing: 3px;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  .plates-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 24px;
  }
  .plate-chip {
    font-family: var(--font-mono);
    font-size: 1.4rem;
    font-weight: 400;
    letter-spacing: 4px;
    color: #000;
    background: var(--accent);
    padding: 10px 20px;
    border-radius: 8px;
    box-shadow: 0 0 20px rgba(0,230,118,0.35);
    animation: plate-in 0.4s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
  }
  @keyframes plate-in {
    from { opacity: 0; transform: scale(0.8) translateY(10px); }
    to   { opacity: 1; transform: scale(1) translateY(0); }
  }
  .no-plates {
    font-size: 0.9rem;
    color: var(--muted);
    font-style: italic;
  }

  .result-media-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .result-media-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
    background: var(--surface2);
  }
  .result-media-title { font-size: 0.85rem; font-weight: 600; color: var(--text); }
  .btn-download {
    display: flex; align-items: center; gap: 6px;
    padding: 7px 14px;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--accent2);
    background: transparent;
    border: 1px solid var(--accent2);
    border-radius: 6px;
    cursor: pointer;
    text-decoration: none;
    transition: all 0.2s;
  }
  .btn-download:hover {
    background: rgba(0,184,212,0.1);
    box-shadow: 0 0 12px rgba(0,184,212,0.2);
  }
  .result-media { display: flex; justify-content: center; align-items: center; background: #000; }
  .result-media img, .result-media video { max-width: 100%; max-height: 500px; object-fit: contain; display: block; }

  /* ERROR */
  #error-box {
    display: none;
    margin-top: 20px;
    padding: 14px 18px;
    border: 1px solid #ff4444;
    border-radius: 8px;
    background: rgba(255,68,68,0.08);
    color: #ff8888;
    font-size: 0.88rem;
    font-family: var(--font-mono);
  }

  /* CORNER DECO */
  .corner-tl, .corner-br {
    position: fixed;
    width: 120px; height: 120px;
    pointer-events: none;
    z-index: 0;
    opacity: 0.3;
  }
  .corner-tl { top: 0; left: 0; border-top: 2px solid var(--accent); border-left: 2px solid var(--accent); }
  .corner-br { bottom: 0; right: 0; border-bottom: 2px solid var(--accent2); border-right: 2px solid var(--accent2); }
</style>
</head>
<body>
<div class="corner-tl"></div>
<div class="corner-br"></div>
<div class="wrapper">
  <header>
    <div class="logo-line">
      <span class="logo-badge">AI · YOLOv8 · EasyOCR</span>
    </div>
    <h1>Number Plate<br/>Recognition</h1>
    <p class="subtitle">Upload an image or video — the model detects &amp; reads every licence plate automatically</p>
  </header>

  <!-- UPLOAD ZONE -->
  <div class="upload-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
    <div class="upload-icon">
      <svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="4" y="18" width="56" height="36" rx="5" stroke="#00e676" stroke-width="2" fill="none"/>
        <rect x="10" y="24" width="24" height="16" rx="2" stroke="#00e676" stroke-width="1.5" fill="none"/>
        <circle cx="46" cy="32" r="6" stroke="#00b8d4" stroke-width="1.5" fill="none"/>
        <line x1="32" y1="10" x2="32" y2="30" stroke="#00e676" stroke-width="2"/>
        <polyline points="24,16 32,8 40,16" stroke="#00e676" stroke-width="2" fill="none" stroke-linejoin="round"/>
      </svg>
    </div>
    <div class="upload-title">Drop file here or click to browse</div>
    <div class="upload-sub">Images and videos supported<br/>Max size: 200 MB</div>
    <div class="upload-types">
      <span class="type-tag">.jpg</span>
      <span class="type-tag">.png</span>
      <span class="type-tag">.bmp</span>
      <span class="type-tag">.webp</span>
      <span class="type-tag">.mp4</span>
      <span class="type-tag">.avi</span>
      <span class="type-tag">.mov</span>
      <span class="type-tag">.mkv</span>
    </div>
  </div>
  <input type="file" id="fileInput" accept=".jpg,.jpeg,.png,.bmp,.webp,.mp4,.avi,.mov,.mkv"/>

  <!-- PREVIEW -->
  <div id="preview-section">
    <div class="preview-card">
      <div class="preview-header">
        <span class="preview-filename" id="previewName">—</span>
        <span class="preview-size" id="previewSize">—</span>
      </div>
      <div class="preview-media" id="previewMedia"></div>
    </div>
    <button class="btn-run" id="runBtn" onclick="runInference()">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
      Run Plate Detection
    </button>
  </div>

  <!-- PROGRESS -->
  <div id="progress-section">
    <div class="progress-bar-wrap">
      <div class="progress-bar-fill" id="progressBar"></div>
    </div>
    <div class="progress-label" id="progressLabel">Initialising…</div>
  </div>

  <!-- ERROR -->
  <div id="error-box"></div>

  <!-- RESULTS -->
  <div id="results-section">
    <div class="section-label">Detected Plates</div>
    <div class="plates-grid" id="platesGrid"></div>

    <div class="section-label">Labelled Output</div>
    <div class="result-media-wrap">
      <div class="result-media-header">
        <span class="result-media-title" id="resultTitle">Output</span>
        <a class="btn-download" id="downloadBtn" href="#" download>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M19 9h-4V3H9v6H5l7 7 7-7zM5 18v2h14v-2H5z"/></svg>
          Download
        </a>
      </div>
      <div class="result-media" id="resultMedia"></div>
    </div>
  </div>
</div>

<script>
let selectedFile = null;

// ── DRAG & DROP ──
const dropZone = document.getElementById('dropZone');
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
document.getElementById('fileInput').addEventListener('change', e => {
  if (e.target.files.length) handleFile(e.target.files[0]);
});

// ── FILE SELECTION ──
function handleFile(file) {
  selectedFile = file;
  const ext = file.name.split('.').pop().toLowerCase();

  // show preview
  const previewMedia = document.getElementById('previewMedia');
  previewMedia.innerHTML = '';
  document.getElementById('previewName').textContent = file.name;
  document.getElementById('previewSize').textContent = formatBytes(file.size);

  const url = URL.createObjectURL(file);
  const imageExts = ['jpg','jpeg','png','bmp','webp'];
  const videoExts = ['mp4','avi','mov','mkv'];

  if (imageExts.includes(ext)) {
    const img = document.createElement('img');
    img.src = url;
    previewMedia.appendChild(img);
  } else if (videoExts.includes(ext)) {
    const vid = document.createElement('video');
    vid.src = url; vid.controls = true; vid.muted = true;
    previewMedia.appendChild(vid);
  }

  document.getElementById('preview-section').style.display = 'block';
  document.getElementById('results-section').style.display = 'none';
  document.getElementById('error-box').style.display = 'none';
  document.getElementById('progress-section').style.display = 'none';
}

// ── INFERENCE ──
async function runInference() {
  if (!selectedFile) return;

  const runBtn = document.getElementById('runBtn');
  runBtn.disabled = true;
  document.getElementById('progress-section').style.display = 'block';
  document.getElementById('results-section').style.display = 'none';
  document.getElementById('error-box').style.display = 'none';

  const isVideo = ['mp4','avi','mov','mkv'].includes(selectedFile.name.split('.').pop().toLowerCase());
  animateProgress(isVideo);

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const resp = await fetch('/process', { method: 'POST', body: formData });
    const data = await resp.json();

    if (!resp.ok || data.error) {
      showError(data.error || 'Processing failed.');
    } else {
      showResults(data, isVideo);
    }
  } catch (err) {
    showError('Network error: ' + err.message);
  } finally {
    runBtn.disabled = false;
    document.getElementById('progress-section').style.display = 'none';
  }
}

let progressInterval;
function animateProgress(isVideo) {
  const bar = document.getElementById('progressBar');
  const label = document.getElementById('progressLabel');
  const steps = isVideo
    ? ['Loading model…', 'Reading video frames…', 'Detecting plates…', 'Running OCR…', 'Encoding output…']
    : ['Loading model…', 'Detecting licence plates…', 'Running OCR…', 'Annotating image…'];
  let pct = 5;
  let stepIdx = 0;
  bar.style.width = pct + '%';
  label.textContent = steps[0];
  clearInterval(progressInterval);
  progressInterval = setInterval(() => {
    if (pct < 90) {
      pct += isVideo ? 1.2 : 3;
      bar.style.width = pct + '%';
    }
    if (stepIdx < steps.length - 1) {
      stepIdx++;
      label.textContent = steps[stepIdx];
    }
  }, isVideo ? 800 : 400);
}

function showResults(data, isVideo) {
  clearInterval(progressInterval);
  document.getElementById('progressBar').style.width = '100%';
  setTimeout(() => {
    document.getElementById('progress-section').style.display = 'none';
    document.getElementById('results-section').style.display = 'block';

    // Plates
    const grid = document.getElementById('platesGrid');
    grid.innerHTML = '';
    if (data.plates && data.plates.length) {
      data.plates.forEach((p, i) => {
        const chip = document.createElement('div');
        chip.className = 'plate-chip';
        chip.style.animationDelay = (i * 0.08) + 's';
        chip.textContent = p;
        grid.appendChild(chip);
      });
    } else {
      grid.innerHTML = '<span class="no-plates">No plates detected — try a clearer image.</span>';
    }

    // Output media
    const resultMedia = document.getElementById('resultMedia');
    resultMedia.innerHTML = '';
    const src = data.output_url + '?t=' + Date.now();
    if (isVideo) {
      const vid = document.createElement('video');
      vid.src = src; vid.controls = true;
      resultMedia.appendChild(vid);
      document.getElementById('resultTitle').textContent = 'Annotated Video';
    } else {
      const img = document.createElement('img');
      img.src = src;
      resultMedia.appendChild(img);
      document.getElementById('resultTitle').textContent = 'Annotated Image';
    }
    const dlBtn = document.getElementById('downloadBtn');
    dlBtn.href = src;
    dlBtn.download = 'anpr_result.' + (isVideo ? 'mp4' : 'jpg');
  }, 300);
}

function showError(msg) {
  clearInterval(progressInterval);
  const box = document.getElementById('error-box');
  box.textContent = '⚠ ' + msg;
  box.style.display = 'block';
}

function formatBytes(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b/1024).toFixed(1) + ' KB';
  return (b/1048576).toFixed(1) + ' MB';
}
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/process', methods=['POST'])
def process():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided.'}), 400

    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'Empty filename.'}), 400

    ext = os.path.splitext(f.filename)[1].lower()
    uid = uuid.uuid4().hex
    input_path = os.path.join(UPLOAD_FOLDER, uid + ext)
    f.save(input_path)

    try:
        if ext in IMAGE_EXTS:
            out_path, plates = process_image(input_path, uid)
        elif ext in VIDEO_EXTS:
            out_path, plates = process_video(input_path, uid)
        else:
            return jsonify({'error': f'Unsupported file type: {ext}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)

    return jsonify({
        'plates': plates,
        'output_url': f'/output/{os.path.basename(out_path)}'
    })

def process_image(path, uid):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Could not read image.")
    annotated, plates = annotate_frame(img, is_video=False)
    out_path = os.path.join(OUTPUT_FOLDER, uid + "_result.jpg")
    cv2.imwrite(out_path, annotated)
    return out_path, plates

def process_video(path, uid):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(3))
    h = int(cap.get(4))
    out_path = os.path.join(OUTPUT_FOLDER, uid + "_result.mp4")

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    ph = defaultdict(lambda: deque(maxlen=15))
    pf = {}
    all_plates = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, plates = annotate_frame(frame, is_video=True, plate_history=ph, plate_final=pf)
        all_plates.update(plates)
        writer.write(annotated)

    cap.release()
    writer.release()
    return out_path, list(all_plates)

@app.route('/output/<filename>')
def serve_output(filename):
    path = os.path.join(OUTPUT_FOLDER, filename)
    if not os.path.exists(path):
        return "Not found", 404
    return send_file(path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
