import os

# Disable telemetry before importing cactus/fastapi
os.environ["CACTUS_TELEMETRY"] = "0"
os.environ["OTEL_SDK_DISABLED"] = "true"

import re
import uuid
import shutil
import cactus
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse

app = FastAPI(title="Mirage Local Number Plate OCR")
if hasattr(app, "_native_telemetry") and app._native_telemetry is not None:
    app._native_telemetry.enabled = lambda: False

# Initialize Mirage once at startup (downloads/caches weights on first run)
mirage = cactus.Mirage()

TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

# Regex pattern to highlight standard alphanumeric license plates (e.g., OD02AB1234)
PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}$")


def boxes_overlap(box_a: list[int], box_b: list[int]) -> bool:
    """Return True if two [x1, y1, x2, y2] bounding boxes overlap."""
    if len(box_a) != 4 or len(box_b) != 4:
        return False
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 < bx1 or ax1 > bx2 or ay2 < by1 or ay1 > by2)


def extract_plate_candidates(mirage_result: dict) -> tuple[list[dict], str]:
    """Filter OCR text to regions overlapping a detected license plate or matching plate regex."""
    text_items = mirage_result.get("text", [])
    object_items = mirage_result.get("objects", [])

    # Find all bounding boxes labeled 'license plate' by Mirage
    plate_boxes = [
        obj["bbox"]
        for obj in object_items
        if "plate" in obj.get("name", "").lower() and "bbox" in obj
    ]

    # Sort top-to-bottom, left-to-right (helpful for two-line bike/commercial plates)
    sorted_items = sorted(
        text_items,
        key=lambda t: (
            round(t.get("bbox", [0, 0, 0, 0])[1] / 50),
            t.get("bbox", [0, 0, 0, 0])[0],
        ),
    )

    candidates = []
    plate_only_text = ""

    for item in sorted_items:
        raw_str = item.get("string", "").strip()
        clean_str = re.sub(r"[^A-Z0-9]", "", raw_str.upper())
        score = round(item.get("score", 0.0), 3)
        bbox = item.get("bbox", [])

        if not clean_str:
            continue

        in_plate_box = any(boxes_overlap(bbox, p_box) for p_box in plate_boxes)
        matches_regex = bool(PLATE_PATTERN.match(clean_str))

        if in_plate_box or matches_regex:
            plate_only_text += clean_str

        candidates.append(
            {
                "raw_text": raw_str,
                "normalized": clean_str,
                "confidence_score": score,
                "bbox": bbox,
                "inside_license_plate_box": in_plate_box,
                "matches_plate_format": matches_regex,
            }
        )

    return candidates, plate_only_text


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/analyze")
async def analyze_plate(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    ext = os.path.splitext(file.filename)[1] or ".jpg"
    temp_path = os.path.join(TEMP_DIR, f"{uuid.uuid4().hex}{ext}")

    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Call local Cactus Mirage OCR + scene description
        raw_mirage = mirage.describe(
            temp_path,
            sections=["text", "objects"],
            fields=["bbox", "score"],
        )

        candidates, detected_plate = extract_plate_candidates(raw_mirage)

        return {
            "filename": file.filename,
            "detected_plate": detected_plate,
            "detected_text_regions": candidates,
            "full_mirage_output": raw_mirage,
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path) 