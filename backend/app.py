"""
Flask backend for Water Segmentation inference.

Endpoints:
    POST /predict          - Upload a TIFF image, get segmentation mask back as PNG
    POST /predict/overlay  - Upload a TIFF image, get overlay visualization as PNG
    POST /predict/json     - Upload a TIFF image, get mask + stats as JSON
    GET  /health           - Health check

Run:
    python -m backend.app
    OR
    cd Cellula-Github && flask --app backend.app run --host 0.0.0.0 --port 8000
"""
import io
import json
import base64
from pathlib import Path

import numpy as np
import torch
import tifffile as tiff
from PIL import Image
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from .export_model import UNet, UNetImproved

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# ---------- globals ----------
MODEL = None
BAND_MIN = None
BAND_MAX = None
DEVICE = torch.device("cpu")
IMG_SIZE = (128, 128)
NUM_BANDS = 12

ALLOWED_EXTENSIONS = {".tif", ".tiff"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


def load_model():
    """Load model weights and normalization params at startup."""
    global MODEL, BAND_MIN, BAND_MAX, IMG_SIZE, NUM_BANDS

    model_dir = Path(__file__).parent / "saved_model"
    params_path = model_dir / "norm_params.json"
    weights_path = model_dir / "water_seg_model.pth"

    # Load normalization params
    if params_path.exists():
        with open(params_path, "r") as f:
            params = json.load(f)
        BAND_MIN = np.array(params["band_min"], dtype=np.float32)
        BAND_MAX = np.array(params["band_max"], dtype=np.float32)
        IMG_SIZE = tuple(params.get("image_size", [128, 128]))
        NUM_BANDS = params.get("num_bands", 12)
        model_type = params.get("model_type", "UNet")
    else:
        BAND_MIN = np.zeros(12, dtype=np.float32)
        BAND_MAX = np.full(12, 255.0, dtype=np.float32)
        model_type = "UNet"

    # Load model
    if model_type == "UNetImproved":
        MODEL = UNetImproved(in_channels=NUM_BANDS).to(DEVICE)
    else:
        MODEL = UNet(in_channels=NUM_BANDS).to(DEVICE)

    if weights_path.exists():
        MODEL.load_state_dict(
            torch.load(weights_path, map_location=DEVICE, weights_only=True)
        )
        print(f"Loaded model weights from {weights_path}")
    else:
        print("WARNING: No model weights found – running with random weights")

    MODEL.eval()
    print("Model ready for inference")


def preprocess(raw_bytes: bytes) -> torch.Tensor:
    """Read TIFF bytes -> normalised float tensor [1, C, H, W]."""
    img = tiff.imread(io.BytesIO(raw_bytes)).astype(np.float32)

    # Handle different shapes
    if img.ndim == 2:
        img = np.stack([img] * NUM_BANDS, axis=-1)
    elif img.ndim == 3 and img.shape[0] == NUM_BANDS:
        img = np.transpose(img, (1, 2, 0))  # CHW -> HWC

    # Resize if needed
    if img.shape[0] != IMG_SIZE[0] or img.shape[1] != IMG_SIZE[1]:
        bands = []
        for c in range(img.shape[-1]):
            band_pil = Image.fromarray(img[:, :, c])
            band_pil = band_pil.resize((IMG_SIZE[1], IMG_SIZE[0]), Image.BILINEAR)
            bands.append(np.array(band_pil, dtype=np.float32))
        img = np.stack(bands, axis=-1)

    # Normalise per band
    for c in range(img.shape[-1]):
        denom = BAND_MAX[c] - BAND_MIN[c]
        if denom > 0:
            img[:, :, c] = (img[:, :, c] - BAND_MIN[c]) / denom

    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
    return tensor


def predict_mask(tensor: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    """Run inference, return binary mask (H, W) uint8 [0, 255]."""
    with torch.no_grad():
        prob = MODEL(tensor.to(DEVICE)).cpu().numpy()[0, 0]
    mask = (prob >= threshold).astype(np.uint8) * 255
    return mask


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def overlay_to_png_bytes(tensor: torch.Tensor, mask: np.ndarray) -> bytes:
    """Blue-overlay visualization on band-0."""
    band0 = tensor[0, 0].numpy()
    band0 = ((band0 - band0.min()) / (band0.max() - band0.min() + 1e-6) * 255).astype(
        np.uint8
    )
    rgb = np.stack([band0, band0, band0], axis=-1)

    water = mask > 127
    rgb[water, 0] = np.clip(rgb[water, 0].astype(int) * 0.4, 0, 255).astype(np.uint8)
    rgb[water, 1] = np.clip(rgb[water, 1].astype(int) * 0.4, 0, 255).astype(np.uint8)
    rgb[water, 2] = np.clip(
        rgb[water, 2].astype(int) * 0.4 + 180, 0, 255
    ).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def _validate_upload():
    """Validate the uploaded file. Returns (raw_bytes, error_response)."""
    if "file" not in request.files:
        return None, (jsonify(error="No file uploaded"), 400)

    file = request.files["file"]
    if not file.filename:
        return None, (jsonify(error="Empty filename"), 400)

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, (jsonify(error=f"Only TIFF files accepted, got '{ext}'"), 400)

    raw = file.read()
    if len(raw) > MAX_FILE_SIZE:
        return None, (jsonify(error="File too large (max 50 MB)"), 413)

    return raw, None


# ---------- routes ----------

@app.route("/health", methods=["GET", "OPTIONS"])
def health():
    if request.method == 'OPTIONS':
        return '', 204
    return jsonify(status="ok", model_loaded=MODEL is not None)


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """Upload a .tif satellite image and receive a binary segmentation mask (PNG)."""
    raw, err = _validate_upload()
    if err:
        return err

    threshold = request.form.get("threshold", 0.5, type=float)

    try:
        tensor = preprocess(raw)
    except Exception as e:
        return jsonify(error=f"Could not read TIFF: {e}"), 422

    mask = predict_mask(tensor, threshold)
    png_bytes = mask_to_png_bytes(mask)
    return send_file(io.BytesIO(png_bytes), mimetype="image/png")


@app.route("/predict/overlay", methods=["POST", "OPTIONS"])
def predict_overlay():
    """Upload a .tif image and get a coloured overlay visualization (PNG)."""
    raw, err = _validate_upload()
    if err:
        return err

    threshold = request.form.get("threshold", 0.5, type=float)

    try:
        tensor = preprocess(raw)
    except Exception as e:
        return jsonify(error=f"Could not read TIFF: {e}"), 422

    mask = predict_mask(tensor, threshold)
    png_bytes = overlay_to_png_bytes(tensor, mask)
    return send_file(io.BytesIO(png_bytes), mimetype="image/png")


@app.route("/predict/json", methods=["POST", "OPTIONS"])
def predict_json():
    """Upload a .tif image and get mask + stats as JSON (mask as base64 PNG)."""
    raw, err = _validate_upload()
    if err:
        return err

    threshold = request.form.get("threshold", 0.5, type=float)

    try:
        tensor = preprocess(raw)
    except Exception as e:
        return jsonify(error=f"Could not read TIFF: {e}"), 422

    mask = predict_mask(tensor, threshold)
    water_pixels = int(np.sum(mask > 127))
    total_pixels = int(mask.shape[0] * mask.shape[1])

    mask_b64 = base64.b64encode(mask_to_png_bytes(mask)).decode("utf-8")
    overlay_b64 = base64.b64encode(overlay_to_png_bytes(tensor, mask)).decode("utf-8")

    return jsonify(
        mask_png_base64=mask_b64,
        overlay_png_base64=overlay_b64,
        water_pixels=water_pixels,
        total_pixels=total_pixels,
        water_percentage=round(water_pixels / total_pixels * 100, 2),
        image_size=list(IMG_SIZE),
    )


# ---------- startup ----------
load_model()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
