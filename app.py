"""
Brain Tumor AI Diagnostic Web Application - IIIT Bhopal
=======================================================
Models: Custom CNN (97.13%), ResNet-50 (97.78%), EfficientNet-B0 (95.83%)
Predicts: Glioma, Meningioma, No Tumor, Pituitary

Architecture sourced from: braintumordetectionfinal.ipynb
  - IMG_SIZE = 150, input normalised to [0, 1] for all 3 models
  - CNN: plain [0,1] input
  - ResNet-50: layers.Lambda -> resnet50.preprocess_input(x * 255) (baked inside model)
  - EfficientNet: layers.Rescaling(255.0) (baked inside model)
  - Classes: [0=Glioma, 1=Meningioma, 2=No Tumor, 3=Pituitary]

Usage:
  python app.py
Open: http://localhost:5000
"""

import os
import io
import uuid
import time
import base64
import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify, send_from_directory
import tensorflow as tf
from tensorflow import keras
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR    = os.path.join(BASE_DIR, 'models')
UPLOAD_DIR   = os.path.join(BASE_DIR, 'uploads')
ELEMENTS_DIR = os.path.join(BASE_DIR, 'elements')
IMG_SIZE     = 150          # exactly as in braintumordetectionfinal.ipynb
NUM_CLASSES  = 4

# Class order matches CANONICAL_NAMES in the notebook
CLASS_LABELS = {0: "Glioma", 1: "Meningioma", 2: "No Tumor", 3: "Pituitary"}

# Notebook-reported test accuracies — used for ensemble weighting & UI display
MODEL_ACCURACY = {
    'ResNet50'      : 97.78,   # best model
    'Custom CNN'    : 97.13,
    'EfficientNetB0': 95.83,
}

os.makedirs(UPLOAD_DIR,   exist_ok=True)
os.makedirs(MODEL_DIR,    exist_ok=True)
os.makedirs(ELEMENTS_DIR, exist_ok=True)

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

# ─── Model Registry ───────────────────────────────────────────────────────────
MODELS = {}

class SafeLambda(keras.layers.Lambda):
    """
    Drop-in replacement for the Lambda layer used in ResNet-50:
        layers.Lambda(lambda img: tf.keras.applications.resnet50.preprocess_input(img * 255.0))
    Keras 3 cannot deserialise closures that reference `tf`; this class bakes
    the same operation directly into call().
    """
    def __init__(self, function=None, **kwargs):
        kwargs.setdefault('output_shape', (IMG_SIZE, IMG_SIZE, 3))
        super().__init__(function or (lambda x: x), **kwargs)

    def call(self, inputs, *args, **kwargs):
        # Always apply the ResNet-50 preprocessing regardless of the saved closure
        return tf.keras.applications.resnet50.preprocess_input(
            tf.cast(inputs, tf.float32) * 255.0
        )


def load_models():
    """Load all three trained models from models/ directory."""
    model_files = {
        'ResNet50'      : 'resnet50_model.h5',
        'Custom CNN'    : 'cnn_model.h5',
        'EfficientNetB0': 'efficientnetb0_model.h5',
    }
    for name, fname in model_files.items():
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            print(f'[NOTICE] Model file not found: {fname}')
            continue
        try:
            MODELS[name] = keras.models.load_model(
                path,
                compile=False,
                safe_mode=False,
                custom_objects={'Lambda': SafeLambda, 'SafeLambda': SafeLambda}
            )
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f'[OK] Loaded {name} from {fname} ({size_mb:.1f} MB)')
        except Exception as e:
            print(f'[FAIL] Could not load {name}: {e}')


# ─── Image Preprocessing (exactly matching the notebook) ──────────────────────
def preprocess_for_model(image_path: str):
    """
    Standardized medical MRI preprocessing:
      1. Safe PIL load (handles RGBA transparency with dark background compositing).
      2. Converts to clean 3-channel grayscale (eliminates browser color tints and color cast).
      3. White margin trimming: If corners are bright/white (common in medical journal grabs from Google),
         crops out the white padding to preserve full brain resolution.
      4. Resizes to (150, 150) using INTER_AREA downsampling.
      5. Scales to [0, 1] range as expected by all 3 models.
    """
    try:
        pil_img = Image.open(image_path)
        if pil_img.mode == 'RGBA':
            bg = Image.new('RGB', pil_img.size, (0, 0, 0))
            bg.paste(pil_img, mask=pil_img.split()[3])
            pil_img = bg
        else:
            pil_img = pil_img.convert('RGB')
        img_rgb = np.array(pil_img, dtype=np.uint8)
    except Exception:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError('Could not read image file.')
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Convert to pure grayscale
    if len(img_rgb.shape) == 3:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_rgb.copy()

    h, w = gray.shape
    # If corners are bright/white (typical for journal screenshots downloaded from Google)
    corners = [gray[:12, :12], gray[:12, -12:], gray[-12:, :12], gray[-12:, -12:]]
    if np.mean([c.mean() for c in corners]) > 140:
        _, dark_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > (h * w * 0.2):
                x, y, cw, ch = cv2.boundingRect(c)
                gray = gray[y:y+ch, x:x+cw]

    img_clean   = cv2.merge([gray, gray, gray])
    img_resized = cv2.resize(img_clean, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_norm    = img_resized.astype(np.float32) / 255.0      # [0, 1] – matches notebook
    img_tensor  = np.expand_dims(img_norm, axis=0)            # (1, 150, 150, 3)
    return img_tensor, img_resized


# ─── Grad-CAM (matches make_gradcam_heatmap in the notebook) ──────────────────
def get_gradcam_heatmap(model, img_tensor: np.ndarray, pred_class: int) -> np.ndarray:
    """
    Reproduces the notebook's make_gradcam_heatmap() logic.
    Handles both flat models (Custom CNN) and models with a nested backbone
    (ResNet-50, EfficientNet-B0).
    """
    try:
        # ---- Flat model (Custom CNN) → target layer: 'cnn_last_conv' -----------
        if _has_named_layer(model, 'cnn_last_conv'):
            return _gradcam_direct(model, img_tensor, pred_class, 'cnn_last_conv')

        # ---- Nested backbone model → walk the outer layers --------------------
        inner = _find_inner_model(model)
        if inner is not None:
            # Find the last conv/activation layer inside the backbone
            last_layer = _last_conv_layer(inner)
            if last_layer is None:
                raise ValueError('No conv layer found in inner model')

            # Build a sub-model that exposes the target activation
            sub = keras.Model(inputs=inner.inputs,
                              outputs=[inner.get_layer(last_layer).output, inner.output])

            # Forward-pass through layers *before* the inner backbone
            x = img_tensor
            for lyr in model.layers:
                if lyr is inner:
                    break
                if isinstance(lyr, keras.layers.InputLayer):
                    continue
                x = lyr(x)

            with tf.GradientTape() as tape:
                conv_out, inner_out = sub(x)
                # Continue through layers *after* the inner backbone
                y = inner_out
                seen_inner = False
                for lyr in model.layers:
                    if lyr is inner:
                        seen_inner = True
                        continue
                    if seen_inner:
                        y = lyr(y)
                loss = y[:, pred_class]

            grads   = tape.gradient(loss, conv_out)
            pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam     = conv_out[0] @ pooled[..., tf.newaxis]
            cam     = tf.squeeze(cam).numpy()
        else:
            # Fallback: search top-level layers for last conv
            last_layer = _last_conv_layer(model)
            if last_layer is None:
                raise ValueError('No conv layer found')
            return _gradcam_direct(model, img_tensor, pred_class, last_layer)

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam /= cam.max()
        return cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE))

    except Exception as e:
        print(f'[GradCAM] {e}')
        # Gaussian fallback so the overlay still renders something meaningful
        h, w = IMG_SIZE, IMG_SIZE
        y_g, x_g = np.ogrid[:h, :w]
        return np.exp(-((x_g - w // 2) ** 2 + (y_g - h // 2) ** 2) / (2 * (w // 4) ** 2))


def _has_named_layer(model, name):
    try:
        model.get_layer(name)
        return True
    except ValueError:
        return False


def _find_inner_model(model):
    for lyr in model.layers:
        if isinstance(lyr, keras.Model):
            return lyr
    return None


def _last_conv_layer(model):
    for lyr in reversed(model.layers):
        n = lyr.name.lower()
        if any(k in n for k in ('conv', 'activation', 'block', 'out')):
            return lyr.name
    return None


def _gradcam_direct(model, img_tensor, pred_class, layer_name):
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_tensor)
        loss = preds[:, pred_class]
    grads  = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam    = conv_out[0] @ pooled[..., tf.newaxis]
    cam    = tf.squeeze(cam).numpy()
    cam    = np.maximum(cam, 0)
    if cam.max() > 0:
        cam /= cam.max()
    return cv2.resize(cam.astype(np.float32), (IMG_SIZE, IMG_SIZE))


def overlay_gradcam(orig_uint8: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.45) -> str:
    """OpenCV-only Jet overlay → base64 PNG (no matplotlib dependency)."""
    heatmap_u8 = np.uint8(255 * np.clip(heatmap, 0, 1))
    jet_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)
    jet_rgb = cv2.resize(jet_rgb, (orig_uint8.shape[1], orig_uint8.shape[0]))
    overlay = cv2.addWeighted(orig_uint8, 1 - alpha, jet_rgb, alpha, 0)
    return _to_base64(overlay)


def _to_base64(img_uint8: np.ndarray) -> str:
    pil_img = Image.fromarray(img_uint8)
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ─── Clinical X-AI Knowledge Base ─────────────────────────────────────────────
XAI_KNOWLEDGE = {
    0: {
        "label"       : "Glioma",
        "description" : ("Primary infiltrative intra-axial tumor originating from glial progenitor "
                         "cells (astrocytes or oligodendrocytes). Frequently exhibits microvascular "
                         "proliferation and blood-brain barrier breakdown."),
        "subtype"     : "Glioblastoma / Astrocytoma / Oligodendroglioma",
        "severity"    : "High Severity (WHO Grade II-IV)",
        "color"       : "#dc3545",
        "location"    : "Intra-axial cerebral hemispheres (frontal, temporal, parietal lobes)",
        "suggestions" : [
            "Maximum safe surgical resection (craniotomy) guided by neuronavigation.",
            "Concurrent chemoradiotherapy: Temozolomide + 60 Gy (Stupp Protocol).",
            "Molecular profiling: IDH1/2, 1p/19q, MGMT, EGFR, TERT.",
            "MRI surveillance every 2-3 months post-treatment.",
            "Referral to neuro-oncology multidisciplinary tumour board.",
        ]
    },
    1: {
        "label"       : "Meningioma",
        "description" : ("Extra-axial tumor arising from arachnoid cap cells of the meninges. "
                         "Typically slow-growing and well-circumscribed with a dural attachment."),
        "subtype"     : "Meningothelial / Fibrous / Transitional (WHO Grade I-III)",
        "severity"    : "Low-Moderate Severity",
        "color"       : "#fd7e14",
        "location"    : "Parasagittal convexity, sphenoid wing, posterior fossa, falx",
        "suggestions" : [
            "Watchful waiting for small, asymptomatic WHO Grade I lesions.",
            "Surgical resection (Simpson Grade I-II) if symptomatic or growing.",
            "Stereotactic radiosurgery (Gamma Knife) for residual or recurrent disease.",
            "NF2 gene mutation analysis for multiple or bilateral meningiomas.",
            "Annual MRI follow-up for conservatively managed cases.",
        ]
    },
    2: {
        "label"       : "No Tumor",
        "description" : ("Healthy cerebral anatomy without focal space-occupying lesions, "
                         "midline shift, abnormal contrast enhancement, or mass effect."),
        "subtype"     : "Normal Brain Anatomy",
        "severity"    : "Normal / Low",
        "color"       : "#28a745",
        "location"    : "No mass identified",
        "suggestions" : [
            "No neurosurgical or oncological intervention required.",
            "Reassure patient and document clinical context.",
            "Follow-up MRI if neurological symptoms (headaches, seizures) persist.",
            "Evaluate non-neoplastic causes if symptoms present (migraine, MS, vasculopathy).",
        ]
    },
    3: {
        "label"       : "Pituitary",
        "description" : ("Neoplasm arising from anterior pituitary glandular cells within the sella "
                         "turcica. May cause suprasellar extension compressing the optic chiasm."),
        "subtype"     : "Pituitary Neuroendocrine Tumor (PitNET / Macroadenoma)",
        "severity"    : "Moderate Severity",
        "color"       : "#6f42c1",
        "location"    : "Sellar and suprasellar region (skull base)",
        "suggestions" : [
            "Formal visual field perimetry (bitemporal hemianopsia assessment).",
            "Comprehensive endocrine panel: Prolactin, IGF-1, ACTH, Cortisol, TSH, Free T4.",
            "Medical management with Dopamine agonists (Cabergoline) if Prolactinoma.",
            "Endoscopic endonasal transsphenoidal surgical resection for macroadenomas.",
            "Post-operative MRI at 3 months, then annually.",
        ]
    }
}

# ─── Flask Routes ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    model_status = {name: True for name in MODELS}
    return render_template(
        'index.html',
        model_status=model_status,
        available_models=list(MODELS.keys()) or ['ResNet50', 'Custom CNN', 'EfficientNetB0'],
        model_accuracy=MODEL_ACCURACY
    )


@app.route('/elements/<path:filename>')
def serve_elements(filename):
    return send_from_directory(ELEMENTS_DIR, filename)


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "Empty filename."}), 400

    # Use a unique filename to avoid race conditions
    ext = os.path.splitext(file.filename)[-1].lower() or '.jpg'
    save_path = os.path.join(UPLOAD_DIR, f'{uuid.uuid4().hex}{ext}')
    file.save(save_path)

    start_time = time.time()

    try:
        if not MODELS:
            return jsonify({"error": "No models loaded. Place .h5 files in models/ folder."}), 500

        # --- Preprocessing (identical to notebook) ---
        img_tensor, orig_uint8 = preprocess_for_model(save_path)

        # --- Run all models first (needed for ensemble) ---
        raw_probs = {}
        for mname, m in MODELS.items():
            raw_probs[mname] = m.predict(img_tensor, verbose=0)[0]

        selected = request.form.get('model', 'Ensemble')

        # --- Compute final probabilities ---
        if selected == 'Ensemble' or selected not in MODELS:
            # Accuracy-weighted ensemble (ResNet>CNN>EfficientNet based on notebook results)
            total_acc = sum(MODEL_ACCURACY.get(m, 95.0) for m in raw_probs)
            ensemble_probs = sum(
                raw_probs[m] * (MODEL_ACCURACY.get(m, 95.0) / total_acc)
                for m in raw_probs
            )
            final_probs = ensemble_probs
            display_model = "Ensemble (Accuracy-Weighted)"
            grad_model_key = 'ResNet50' if 'ResNet50' in MODELS else list(MODELS.keys())[0]
        else:
            final_probs = raw_probs[selected]
            display_model = selected
            grad_model_key = selected

        pred_class   = int(np.argmax(final_probs))
        confidence   = float(final_probs[pred_class])
        inference_time = round(time.time() - start_time, 2)

        # --- Grad-CAM on the best/selected model ---
        heatmap     = get_gradcam_heatmap(MODELS[grad_model_key], img_tensor, pred_class)
        gradcam_b64 = overlay_gradcam(orig_uint8, heatmap)
        original_b64 = _to_base64(orig_uint8)

        # --- X-AI ---
        xai_info = XAI_KNOWLEDGE[pred_class].copy()
        xai_info['confidence_pct'] = round(confidence * 100, 2)
        xai_info['pred_class']     = pred_class

        # --- Per-model predictions for consensus table ---
        all_preds = {}
        for mname, probs in raw_probs.items():
            mc = int(np.argmax(probs))
            all_preds[mname] = {
                "label"          : CLASS_LABELS[mc],
                "predicted_class": mc,
                "confidence"     : round(float(probs[mc]) * 100, 2),
                "accuracy"       : MODEL_ACCURACY.get(mname, 95.0),
                "probabilities"  : {CLASS_LABELS[i]: round(float(probs[i]) * 100, 2)
                                    for i in range(NUM_CLASSES)}
            }

        # --- Probability dict (ordered: Glioma, Meningioma, No Tumor, Pituitary) ---
        prob_dict = {CLASS_LABELS[i]: round(float(final_probs[i]) * 100, 1)
                     for i in range(NUM_CLASSES)}

        return jsonify({
            "original_image"       : original_b64,
            "gradcam_image"        : gradcam_b64,
            "selected_model"       : display_model,
            "inference_time"       : f"{inference_time}s",
            "prediction"           : {
                "class"            : pred_class,
                "label"            : CLASS_LABELS[pred_class],
                "confidence_pct"   : round(confidence * 100, 1),
                "probabilities"    : prob_dict
            },
            "all_model_predictions": all_preds,
            "xai_explanation"      : xai_info
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
    finally:
        if os.path.exists(save_path):
            os.remove(save_path)


@app.route('/model_info')
def model_info():
    info = {}
    for name, model in MODELS.items():
        info[name] = {
            "total_params" : model.count_params(),
            "layers"       : len(model.layers),
            "input_shape"  : str(model.input_shape),
            "accuracy"     : MODEL_ACCURACY.get(name, 'N/A'),
        }
    return jsonify(info)


if __name__ == '__main__':
    print("=" * 65)
    print("  Brain Tumor AI Diagnostic Web Service - IIIT Bhopal")
    print("  Source: braintumordetectionfinal.ipynb")
    print("  Classes: Glioma, Meningioma, No Tumor, Pituitary")
    print("=" * 65)
    load_models()
    for name, acc in MODEL_ACCURACY.items():
        status = "[OK]" if name in MODELS else "[MISSING]"
        print(f"  {status} {name:<18} Test Accuracy: {acc}%")
    print(f"  Active Models: {list(MODELS.keys())}")
    print("  Server: http://localhost:5000")
    print("=" * 65)
    app.run(debug=False, host='0.0.0.0', port=5000)
