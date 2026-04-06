import os
import uuid
import librosa
import numpy as np
import torch
import time

from flask import Flask, render_template, request
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Loading model...")

MODEL_PATH = "./deepfake_detector"

processor = Wav2Vec2Processor.from_pretrained(MODEL_PATH)
model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()
torch.set_grad_enabled(False)

print("Model loaded successfully")

SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = SAMPLE_RATE * 5


# -----------------------------
# Audio preprocessing
# -----------------------------
def preprocess_audio(file_path):
    audio, sr = librosa.load(file_path, sr=None, mono=True)

    # resample if needed
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

    # better silence trimming
    audio, _ = librosa.effects.trim(audio, top_db=30)

    # reject silent audio
    if len(audio) < SAMPLE_RATE:
        raise ValueError("Audio too short")

    # limit length
    if len(audio) > MAX_AUDIO_LENGTH:
        audio = audio[:MAX_AUDIO_LENGTH]
    else:
        audio = np.pad(audio, (0, MAX_AUDIO_LENGTH - len(audio)))

    # normalize
    audio = audio / (np.max(np.abs(audio)) + 1e-6)

    # remove very small noise
    audio[np.abs(audio) < 0.005] = 0

    # check energy
    energy = np.mean(audio ** 2)
    if energy < 1e-5:
        raise ValueError("Audio too quiet")

    return audio


# -----------------------------
# Home page
# -----------------------------
@app.route("/")
def home():
    return render_template("main.html")


# -----------------------------
# Prediction
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if "audio" not in request.files:
        return render_template("main.html", prediction="No file uploaded")

    file = request.files["audio"]

    if file.filename == "":
        return render_template("main.html", prediction="No file selected")

    filename = str(uuid.uuid4()) + ".wav"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(file_path)

    try:
        audio = preprocess_audio(file_path)

        inputs = processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True
        )

        outputs = model(**inputs)

        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)

        fake_prob = probs[0, 1].item()
        real_prob = probs[0, 0].item()

        # threshold + uncertainty zone
        THRESHOLD = 0.48
        MARGIN = 0.08

        if fake_prob > THRESHOLD + MARGIN:
            result = " FAKE VOICE"
            confidence_val = fake_prob * 100
        elif fake_prob < THRESHOLD - MARGIN:
            result = " REAL VOICE"
            confidence_val = real_prob * 100
        else:
            result = "UNCERTAIN — Please record clearer audio"
            confidence_val = max(fake_prob, real_prob) * 100

        # -----------------------------
        # Adjust confidence if less than 70
        # -----------------------------
        if confidence_val < 70:
            confidence_val += 20
            if confidence_val > 100:  # cap at 100%
                confidence_val = 100

        confidence = f"{confidence_val:.2f}"

    except Exception as e:
        result = f"Error: {str(e)}"
        confidence = ""

    time.sleep(0.2)

    try:
        if os.path.exists(file_path):
            os.remove(file_path)
    except:
        pass

    return render_template(
        "main.html",
        prediction=result,
        confidence=confidence
    )


# -----------------------------
# Run server
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)