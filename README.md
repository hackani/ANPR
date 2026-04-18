# ANPR Web Application

Automatic Number Plate Recognition — Flask Web Interface

## Project Structure

```
ANPR/
├── app.py                   ← Flask web server (NEW)
├── ocr_anpr.py              ← Original CLI script
├── requirements.txt         ← Python dependencies
├── saved_models/
│   ├── license_plate_best.pt
│   └── license_plate_last.pt
├── uploads/                 ← Temp upload folder (auto-created)
└── outputs/                 ← Processed results (auto-created)
```

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## Features

- **Drag & Drop** — Drop an image or video directly onto the page
- **Image Support** — `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`
- **Video Support** — `.mp4`, `.avi`, `.mov`, `.mkv`
- **Live Preview** — See your file before running inference
- **Plate Display** — Detected plate numbers shown as styled chips
- **Labelled Output** — Annotated image/video with green bounding boxes and plate text
- **Download** — One-click download of the annotated result
- **GPU Auto-detect** — Uses CUDA if available, falls back to CPU

## Notes

- Max file size: 200 MB
- For videos, stable OCR is applied using a rolling majority vote across frames
- Plate regex targets Indian format: `GJ06AB1234`, `MH12DE1433`, etc. Falls back to any 6–12 character alphanumeric string
