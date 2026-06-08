from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os
import tempfile
import json

app = Flask(__name__)
CORS(app)

# ── Load optimal threshold ───────────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.5

def load_threshold(config_path="model_config.json"):
    try:
        with open(config_path) as f:
            return float(json.load(f)["threshold"])
    except Exception as e:
        print(f"Warning: could not load threshold from {config_path}: {e}")
        print(f"Falling back to default threshold {DEFAULT_THRESHOLD}")
        return DEFAULT_THRESHOLD

THRESHOLD = load_threshold()
print(f"Using decision threshold: {THRESHOLD:.4f}")

# ── Load model ───────────────────────────────────────────────────────────────
def load_model():
    for path, kwargs in [
        ("model_offence.keras", {"safe_mode": False}),
        ("model_offence.h5",    {"compile": False}),
    ]:
        if not os.path.exists(path):
            continue
        try:
            m = tf.keras.models.load_model(path, **kwargs)
            print(f"Model loaded successfully from {path}")
            return m
        except Exception as e:
            print(f"Error loading {path}: {e}")

    print("WARNING: no model file could be loaded.")
    return None

model = load_model()

# ── MobileNetV2 feature extractor ────────────────────────────────────────────
base_model = tf.keras.applications.MobileNetV2(
    include_top=False,
    weights="imagenet",
    pooling="avg"
)
base_model.trainable = False

# ── Feature helpers ──────────────────────────────────────────────────────────
def extract_frames(video_path, n_frames=16):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return np.zeros((n_frames, 224, 224, 3), np.float32)

    segments = np.linspace(0, total, n_frames + 1, dtype=int)
    frames   = []

    for i in range(n_frames):
        start, end    = segments[i], segments[i + 1]
        frame_idx     = np.random.randint(start, max(start + 1, end))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if not ret:
            frames.append(np.zeros((224, 224, 3), np.float32))
            continue

        frame = cv2.resize(frame, (224, 224))
        frames.append(frame.astype(np.float32))

    cap.release()
    return np.array(frames, np.float32)


def compute_motion(frames):
    flows = []
    prev  = cv2.cvtColor(frames[0].astype(np.uint8), cv2.COLOR_BGR2GRAY)

    for i in range(1, len(frames)):
        curr = cv2.cvtColor(frames[i].astype(np.uint8), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flows.append(np.mean(flow))
        prev = curr

    flows = np.array(flows + [0.0])   # pad last frame
    return flows.reshape(-1, 1)       # (16, 1)


def extract_features(frames):
    """MobileNetV2 spatial features. Returns (16, 1280)."""
    processed = preprocess_input(frames.astype(np.float32))
    return base_model.predict(processed, verbose=0)


def build_clip_features(video_path):
    frames      = extract_frames(video_path)
    frame_feat  = extract_features(frames)     # (16, 1280)
    motion_feat = compute_motion(frames)       # (16, 1)
    return np.concatenate([frame_feat, motion_feat], axis=1)  # (16, 1281)


# ── Prediction helpers ───────────────────────────────────────────────────────
def format_result(raw_score, threshold):
    label      = "Offence" if raw_score >= threshold else "No Offence"
    confidence = float(raw_score) * 100 if raw_score >= threshold else (1 - float(raw_score)) * 100
    return {
        "success":       True,
        "prediction":    float(raw_score),
        "threshold":     float(threshold),
        "label":         label,
        "confidence":    round(confidence, 2),
        "display_label": "Foul Tackle" if label == "Offence" else "Clean Tackle",
    }


def process_multi_clip_video(video_paths):
    try:
        clip_features = [
            np.zeros((16, 1281), np.float32),  # clip_0 (live view)
            np.zeros((16, 1281), np.float32),  # clip_1 (highlight 1)
            np.zeros((16, 1281), np.float32)   # clip_2 (highlight 2 - optional)
        ]

        # Process each provided video clip
        for clip_idx in range(3):
            clip_key = f"clip_{clip_idx}"
            video_path = video_paths.get(clip_key)
            
            if video_path:
                try:
                    clip_features[clip_idx] = build_clip_features(video_path)
                except Exception as e:
                    print(f"Warning: could not process {clip_key}: {e}")
                    # Keep zero features for this clip

        # Shape expected by model: (batch, n_clips, n_frames, feat_dim)
        input_data = np.expand_dims(np.stack(clip_features, axis=0), axis=0)  # (1, 3, 16, 1281)

        raw_score = float(model.predict(input_data, verbose=0)[0][0])
        return format_result(raw_score, THRESHOLD)

    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"success": False, "error": "Model not loaded"}), 500

    # Get video files from request with fallback aliases
    video_clip_0 = request.files.get("clip_0") or request.files.get("video_live")
    video_clip_1 = (
        request.files.get("clip_1")
        or request.files.get("video_highlight")
        or request.files.get("video_highlight_1")
    )
    video_clip_2 = request.files.get("clip_2") or request.files.get("video_highlight_2")

    # Validate at least one video is provided
    if not video_clip_0 and not video_clip_1 and not video_clip_2:
        return (
            jsonify({
                "success": False,
                "error": "At least one video file is required. "
                         "Provide: clip_0, clip_1, clip_2 (or video_live, video_highlight, video_highlight_2)"
            }),
            400,
        )

    temp_files = []
    video_paths = {}

    try:
        # Process clip_0 (live action camera)
        if video_clip_0 and video_clip_0.filename:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            video_clip_0.save(tmp.name)
            tmp.close()
            video_paths["clip_0"] = tmp.name
            temp_files.append(tmp.name)

        # Process clip_1 (highlight camera)
        if video_clip_1 and video_clip_1.filename:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            video_clip_1.save(tmp.name)
            tmp.close()
            video_paths["clip_1"] = tmp.name
            temp_files.append(tmp.name)

        # Process clip_2 (optional highlight camera)
        if video_clip_2 and video_clip_2.filename:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            video_clip_2.save(tmp.name)
            tmp.close()
            video_paths["clip_2"] = tmp.name
            temp_files.append(tmp.name)

        result = process_multi_clip_video(video_paths)
        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        for path in temp_files:
            try:
                os.unlink(path)
            except OSError:
                pass


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None,
        "threshold":    THRESHOLD,
    })


@app.route("/threshold", methods=["POST"])
def update_threshold():
 
    global THRESHOLD
    data = request.get_json(silent=True)
    if not data or "threshold" not in data:
        return jsonify({"success": False, "error": "Missing 'threshold' in request body"}), 400

    val = data["threshold"]
    if not (0.0 < val < 1.0):
        return jsonify({"success": False, "error": "Threshold must be between 0 and 1"}), 400

    THRESHOLD = float(val)
    print(f"Threshold updated to {THRESHOLD:.4f}")
    return jsonify({"success": True, "threshold": THRESHOLD})


if __name__ == "__main__":
    app.run(debug=False, port=5000)