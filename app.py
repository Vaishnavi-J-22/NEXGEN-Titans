from flask import Flask, request, jsonify
import joblib
import os
from utils.audio_utils import base64_to_mp3, extract_features

app = Flask(__name__)

API_KEY = "my_secret_api_key_123"
MODEL_PATH = "model/voice_model.pkl"

# Load model once
model = joblib.load(MODEL_PATH)

@app.route("/api/voice-detection", methods=["POST"])
def detect_voice():
    try:
        print("🔹 Request received")

        # API KEY CHECK
        client_key = request.headers.get("x-api-key")
        if client_key != API_KEY:
            return jsonify({"status": "error", "message": "Invalid API key"}), 401

        data = request.json
        print("🔹 JSON received")

        # Base64 → MP3
        os.makedirs("temp", exist_ok=True)
        audio_path = "temp/input.mp3"
        base64_to_mp3(data["audioBase64"], audio_path)
        print("🔹 Audio decoded")

        # Feature extraction
        features = extract_features(audio_path)
        print("🔹 Features extracted:", features)

        # Prediction
        prediction = model.predict([features])[0]
        confidence = max(model.predict_proba([features])[0])
        print("🔹 Prediction done")

        os.remove(audio_path)

        return jsonify({
            "status": "success",
            "language": data["language"],
            "classification": "AI_GENERATED" if prediction == 1 else "HUMAN",
            "confidenceScore": round(float(confidence), 2),
            "explanation": "Voice pattern analysis"
        })

    except Exception as e:
        print("❌ SERVER ERROR:", str(e))
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

if __name__ == "__main__":
    app.run(debug=False)
