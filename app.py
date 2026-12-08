from flask import Flask, render_template, Response, request, jsonify, send_file
import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import re
import tempfile
import joblib
import threading
import warnings
from io import BytesIO
from spellchecker import SpellChecker
try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

app = Flask(__name__)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

camera = cv2.VideoCapture(0)

DATA_FILE = "data.csv"
MODEL_FILE = "model.pkl"

collect_label = None
predict_mode = True
model = None
current_sentence = ""
last_predicted_sign = None
held_frame_count = 0
last_typed_sign = None
sentence_lock = threading.Lock()
SAVED_TEXT_FILE = "saved_texts.txt"
STABLE_FRAMES_REQUIRED = 15
HAND_WARMUP_FRAMES = 8
hand_present_frames = 0
latest_prediction_sign = "No sign"
latest_prediction_confidence = 0.0
prediction_lock = threading.Lock()
tts_lock = threading.Lock()
tts_status_lock = threading.Lock()
tts_is_speaking = False
spell = SpellChecker()
prefix_pool_cache = {}
collect_status_lock = threading.Lock()
last_collect_status = ""
suggestions_cache_lock = threading.Lock()
cached_active_word = ""
cached_suggestions = []

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but RandomForestClassifier was fitted with feature names",
    category=UserWarning
)

if os.path.exists(MODEL_FILE):
    try:
        model = joblib.load(MODEL_FILE)
    except:
        model = None


def set_prediction_info(sign, confidence):
    global latest_prediction_sign, latest_prediction_confidence
    with prediction_lock:
        latest_prediction_sign = sign
        latest_prediction_confidence = confidence


def get_prediction_info():
    with prediction_lock:
        return latest_prediction_sign, latest_prediction_confidence


def set_tts_status(is_speaking):
    global tts_is_speaking
    with tts_status_lock:
        tts_is_speaking = is_speaking


def get_tts_status():
    with tts_status_lock:
        return tts_is_speaking


def speak_text_worker(text_to_speak):
    set_tts_status(True)
    engine = None
    try:
        with tts_lock:
            if pyttsx3 is None:
                return
            # Use a fresh engine per request; reused engines can stop responding
            # in threaded Flask apps after the first successful run.
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.say(text_to_speak)
            engine.runAndWait()
    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        set_tts_status(False)


def get_current_sentence_text():
    with sentence_lock:
        return current_sentence.strip()


def make_download_filename(sentence, extension):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", sentence.lower()).strip("-")
    slug = (slug[:48] or "sign-message")
    return f"{slug}.{extension}"


def build_sentence_audio(sentence):
    if pyttsx3 is None:
        raise RuntimeError("pyttsx3 is not installed. Run: pip install pyttsx3")

    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    engine = None
    try:
        with tts_lock:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.save_to_file(sentence, path)
            engine.runAndWait()
        with open(path, "rb") as audio_file:
            audio_bytes = audio_file.read()
        if not audio_bytes:
            raise RuntimeError("Could not create audio for this sentence.")
        return audio_bytes
    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        try:
            os.remove(path)
        except OSError:
            pass

def extract_landmarks(hand_landmarks):
    points = []
    wrist = hand_landmarks.landmark[0]

    for lm in hand_landmarks.landmark:
        points.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z
        ])

    max_val = max(max(map(abs, points)), 1e-6)
    points = [p / max_val for p in points]
    return points


def save_sample(label, features):
    file_exists = os.path.exists(DATA_FILE)

    try:
        with open(DATA_FILE, mode="a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = ["label"] + [f"f{i}" for i in range(len(features))]
                writer.writerow(header)
            writer.writerow([label] + features)
        return True, f"Sample saved for {label}"
    except PermissionError:
        return False, "Cannot write to data.csv. Close it in Excel/other app and try again."
    except Exception as exc:
        return False, f"Failed to save sample: {exc}"


def set_collect_status(message):
    global last_collect_status
    with collect_status_lock:
        last_collect_status = message


def get_collect_status():
    with collect_status_lock:
        return last_collect_status


def apply_sign_to_sentence(sign):
    global current_sentence

    normalized_sign = str(sign).strip()
    normalized_lower = normalized_sign.lower()

    with sentence_lock:
        if normalized_lower == "space":
            current_sentence += " "
        elif normalized_lower in ("delete", "backspace", "deleat"):
            current_sentence = current_sentence[:-1]
        else:
            current_sentence += normalized_sign


def get_active_word(sentence):
    trimmed_sentence = sentence.rstrip()
    if not trimmed_sentence:
        return ""
    if sentence.endswith(" "):
        return ""
    return trimmed_sentence.split(" ")[-1]


def get_word_suggestions(active_word, limit=3):
    if not active_word:
        return []

    normalized_word = active_word.lower()
    suggestions = []
    seen = set()

    if normalized_word in spell:
        suggestions.append(normalized_word)
        seen.add(normalized_word)

    correction = spell.correction(normalized_word)
    if correction and correction not in seen:
        suggestions.append(correction)
        seen.add(correction)

    candidates = spell.candidates(normalized_word) or set()

    def candidate_score(word):
        frequency_score = spell.word_frequency._dictionary.get(word, 0)
        prefix_bonus = 1_000_000 if word.startswith(normalized_word) else 0
        return prefix_bonus + frequency_score

    ranked_candidates = sorted(candidates, key=candidate_score, reverse=True)

    for candidate in ranked_candidates:
        if candidate in seen:
            continue
        suggestions.append(candidate)
        seen.add(candidate)
        if len(suggestions) >= limit:
            break

    if normalized_word and normalized_word[0].isalpha():
        first_letter = normalized_word[0]
        if first_letter not in prefix_pool_cache:
            dictionary_items = spell.word_frequency._dictionary.items()
            prefix_words = [
                word for word, _ in sorted(
                    dictionary_items,
                    key=lambda item: item[1],
                    reverse=True
                )
                if word.startswith(first_letter) and word.isalpha()
            ]
            # Keep a bounded high-frequency pool per starting letter.
            prefix_pool_cache[first_letter] = prefix_words[:4000]

        letter_pool = prefix_pool_cache[first_letter]
        prefix_matches = [word for word in letter_pool if word.startswith(normalized_word)]

        for word in prefix_matches:
            if word in seen:
                continue
            suggestions.append(word)
            seen.add(word)
            if len(suggestions) >= limit:
                break

        # Fallback: still return suggestions even for unusual partial tokens.
        if len(suggestions) < limit:
            for word in letter_pool:
                if word in seen:
                    continue
                suggestions.append(word)
                seen.add(word)
                if len(suggestions) >= limit:
                    break

    return suggestions[:limit]


def generate_frames():
    global collect_label, predict_mode, model
    global last_predicted_sign, held_frame_count, last_typed_sign, hand_present_frames

    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_present_frames += 1
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                features = extract_landmarks(hand_landmarks)

                if collect_label:
                    ok, status_message = save_sample(collect_label, features)
                    set_collect_status(status_message)
                    if not ok:
                        cv2.putText(
                            frame,
                            "Close data.csv (Excel) and retry Add Sample",
                            (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                            cv2.LINE_AA
                        )
                    collect_label = None

                if predict_mode and model is not None and hand_present_frames >= HAND_WARMUP_FRAMES:
                    pred = model.predict([features])[0]
                    confidence = 0.0
                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba([features])[0]
                        confidence = float(np.max(probabilities))
                    set_prediction_info(str(pred), confidence)

                    if pred == last_predicted_sign:
                        held_frame_count += 1
                    else:
                        last_predicted_sign = pred
                        held_frame_count = 1
                        last_typed_sign = None

                    if held_frame_count >= STABLE_FRAMES_REQUIRED and pred != last_typed_sign:
                        apply_sign_to_sentence(pred)
                        last_typed_sign = pred
                else:
                    set_prediction_info("No sign", 0.0)
                    last_predicted_sign = None
                    held_frame_count = 0
                    last_typed_sign = None
        else:
            set_prediction_info("No sign", 0.0)
            hand_present_frames = 0
            last_predicted_sign = None
            held_frame_count = 0
            last_typed_sign = None

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/collect", methods=["POST"])
def collect():
    global collect_label
    label = request.form.get("label")

    if not label:
        return jsonify({"status": "error", "message": "Label is required"})

    collect_label = label
    return jsonify({"status": "success", "message": f"Collecting sample for {label}"})


@app.route("/collect_status")
def collect_status():
    return jsonify({"message": get_collect_status()})


@app.route("/toggle_predict", methods=["POST"])
def toggle_predict():
    global predict_mode
    predict_mode = not predict_mode
    return jsonify({"status": "success", "predict_mode": predict_mode})


@app.route("/predict_status")
def predict_status():
    return jsonify({"predict_mode": predict_mode})


@app.route("/prediction_info")
def prediction_info():
    sign, confidence = get_prediction_info()
    return jsonify({
        "sign": sign,
        "confidence": confidence
    })


@app.route("/tts_status")
def tts_status():
    return jsonify({"is_speaking": get_tts_status()})


@app.route("/reload_model", methods=["POST"])
def reload_model():
    global model
    if os.path.exists(MODEL_FILE):
        model = joblib.load(MODEL_FILE)
        return jsonify({"status": "success", "message": "Model reloaded"})
    return jsonify({"status": "error", "message": "Model file not found"})


@app.route("/get_sentence")
def get_sentence():
    with sentence_lock:
        sentence = current_sentence
    return jsonify({"sentence": sentence})


@app.route("/get_suggestions")
def get_suggestions():
    global cached_active_word, cached_suggestions
    with sentence_lock:
        sentence = current_sentence

    active_word = get_active_word(sentence)
    with suggestions_cache_lock:
        if active_word == cached_active_word:
            suggestions = cached_suggestions
        else:
            suggestions = get_word_suggestions(active_word, limit=3)
            cached_active_word = active_word
            cached_suggestions = suggestions

    return jsonify({
        "active_word": active_word,
        "suggestions": suggestions
    })


@app.route("/clear_text", methods=["POST"])
def clear_text():
    global current_sentence
    with sentence_lock:
        current_sentence = ""
    return jsonify({"status": "success", "message": "Sentence cleared"})


@app.route("/set_sentence", methods=["POST"])
def set_sentence():
    global current_sentence
    payload = request.get_json(silent=True) or {}
    sentence = str(payload.get("sentence", ""))
    with sentence_lock:
        current_sentence = sentence
    return jsonify({"status": "success", "sentence": sentence})


@app.route("/save_text", methods=["POST"])
def save_text():
    with sentence_lock:
        sentence = current_sentence

    with open(SAVED_TEXT_FILE, mode="a", encoding="utf-8") as f:
        f.write(sentence + "\n")

    return jsonify({
        "status": "success",
        "message": f"Sentence saved to {SAVED_TEXT_FILE}"
    })


@app.route("/download_text")
def download_text():
    sentence = get_current_sentence_text()
    if not sentence:
        return jsonify({"status": "error", "message": "Sentence is empty"}), 400

    buffer = BytesIO(sentence.encode("utf-8"))
    filename = make_download_filename(sentence, "txt")
    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="text/plain; charset=utf-8"
    )


@app.route("/download_audio")
def download_audio():
    sentence = get_current_sentence_text()
    if not sentence:
        return jsonify({"status": "error", "message": "Sentence is empty"}), 400

    if pyttsx3 is None:
        return jsonify({
            "status": "error",
            "message": "pyttsx3 is not installed. Run: pip install pyttsx3"
        }), 500

    try:
        audio_bytes = build_sentence_audio(sentence)
    except Exception as exc:
        return jsonify({
            "status": "error",
            "message": f"Could not create audio: {exc}"
        }), 500

    buffer = BytesIO(audio_bytes)
    filename = make_download_filename(sentence, "wav")
    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="audio/wav"
    )


@app.route("/speak_text", methods=["POST"])
def speak_text():
    if pyttsx3 is None:
        return jsonify({
            "status": "error",
            "message": "pyttsx3 is not installed. Run: pip install pyttsx3"
        })

    with sentence_lock:
        sentence = current_sentence.strip()

    if not sentence:
        return jsonify({"status": "error", "message": "Sentence is empty"})

    if get_tts_status():
        return jsonify({"status": "error", "message": "Already speaking..."})

    thread = threading.Thread(target=speak_text_worker, args=(sentence,), daemon=True)
    thread.start()

    return jsonify({"status": "success", "message": "Speaking current sentence"})


if __name__ == "__main__":
    app.run(debug=True, threaded=True)