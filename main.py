import io
import os
import time
import json
import base64
import joblib
import requests
import numpy as np
from collections import defaultdict
from PIL import Image
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="CROPSURE AI - Punjab Smart Farming API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- BUILT-IN IP RATE LIMITER ---
rate_buckets: dict[str, list[float]] = defaultdict(list)

def check_rate_limit(request: Request, bucket_name: str, max_requests: int, window_seconds: int = 60):
    raw_ip = request.headers.get("x-forwarded-for") or (request.client.host if request.client else "unknown")
    client_ip = next(iter(raw_ip.split(","))).strip()
    key = f"{bucket_name}:{client_ip}"
    now = time.time()
    rate_buckets[key] = [t for t in rate_buckets[key] if now - t < window_seconds]
    if len(rate_buckets[key]) >= max_requests:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests. Please wait {window_seconds} seconds before trying again."
        )
    rate_buckets[key].append(now)

# 1. Load All 4 Trained Models
crop_model = joblib.load("crop_model.pkl")["model"]

fert_bundle = joblib.load("fertilizer_model.pkl")
fert_model = fert_bundle["model"]
le_soil, le_crop, le_fert = fert_bundle["le_soil"], fert_bundle["le_crop"], fert_bundle["le_fert"]

yield_bundle = joblib.load("yield_model.pkl")
yield_model = yield_bundle["model"]
yield_encoder = yield_bundle["encoder"]

interpreter = Interpreter(model_path="disease_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open("disease_labels.json", "r") as f:
    disease_labels = json.load(f)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "").strip()

def get_weather(city: str):
    try:
        base_weather = "http://openweathermap.org"
        url = f"{base_weather}?q={city},IN&appid={WEATHER_API_KEY}&units=metric"
        res = requests.get(url, timeout=3).json()
        weather_main = next(iter(res["weather"]))["main"]
        return res["main"]["temp"], res["main"]["humidity"], weather_main
    except:
        return 25.0, 62.0, "Clear"

@app.get("/")
def home():
    return {
        "status": "CROPSURE AI Punjab Live & Running!",
        "models_loaded": 4,
        "hybrid_vision_active": bool(GEMINI_API_KEY or GROQ_API_KEY),
        "groq_backup_active": bool(GROQ_API_KEY),
        "rate_limiter_active": True
    }

# --- SECURE ADMIN PASSCODE VERIFICATION (Rate-Limited: 5 attempts / min) ---
class AdminAuth(BaseModel):
    passcode: str

@app.post("/verify-admin")
def verify_admin(data: AdminAuth, request: Request):
    check_rate_limit(request, "admin_login", max_requests=5, window_seconds=60)
    expected = os.getenv("ADMIN_PASSCODE", "").strip()
    if expected and data.passcode == expected:
        return {"status": "authorized"}
    raise HTTPException(status_code=401, detail="Invalid Admin Passcode")

# --- 1. CROP RECOMMENDATION ---
class CropInput(BaseModel):
    N: float
    P: float
    K: float
    ph: float
    rainfall: float
    city: str = "Patiala"
    temperature: float | None = None
    humidity: float | None = None

@app.post("/recommend-crop")
def recommend_crop(data: CropInput, request: Request):
    check_rate_limit(request, "predict", max_requests=20, window_seconds=60)
    live_temp, live_hum, condition = get_weather(data.city)
    temp = data.temperature if data.temperature is not None else live_temp
    hum = data.humidity if data.humidity is not None else live_hum
    pred = crop_model.predict([[data.N, data.P, data.K, temp, hum, data.ph, data.rainfall]])
    recommended = next(iter(pred))
    return {
        "recommended_crop": str(recommended).capitalize(),
        "weather_used": {"city": data.city, "temperature": temp, "humidity": hum, "condition": condition}
    }

# --- 2. FERTILIZER RECOMMENDATION ---
class FertilizerInput(BaseModel):
    temperature: float
    humidity: float
    moisture: float
    soil_type: str
    crop_type: str
    nitrogen: float
    potassium: float
    phosphorous: float

@app.post("/recommend-fertilizer")
def recommend_fertilizer(data: FertilizerInput, request: Request):
    check_rate_limit(request, "predict", max_requests=20, window_seconds=60)
    try:
        soil_enc = next(iter(le_soil.transform([data.soil_type])))
        crop_enc = next(iter(le_crop.transform([data.crop_type])))
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Supported soils: {list(le_soil.classes_)}, crops: {list(le_crop.classes_)}")
    pred_idx = next(iter(fert_model.predict([[data.temperature, data.humidity, data.moisture, soil_enc, crop_enc, data.nitrogen, data.potassium, data.phosphorous]])))
    fert_name = next(iter(le_fert.inverse_transform([pred_idx])))
    return {"recommended_fertilizer": str(fert_name)}

# --- 3. PUNJAB CROP YIELD PREDICTION ---
class YieldInput(BaseModel):
    crop: str
    season: str
    state: str = "Punjab"
    area: float
    rainfall: float
    fertilizer: float
    pesticide: float

@app.post("/predict-yield")
def predict_yield(data: YieldInput, request: Request):
    check_rate_limit(request, "predict", max_requests=20, window_seconds=60)
    try:
        cat_enc = next(iter(yield_encoder.transform([[data.crop, data.season, "Punjab"]])))
    except:
        cat_enc = [-1, -1, -1]
    pred_val = next(iter(yield_model.predict([list(cat_enc) + [data.area, data.rainfall, data.fertilizer, data.pesticide]])))
    return {
        "state": "Punjab",
        "predicted_yield_per_hectare": round(float(pred_val), 2),
        "total_expected_production": round(float(pred_val * data.area), 2),
        "unit": "tonnes"
    }

# --- 4. 3-LAYER HYBRID DISEASE DETECTION (Edge-TFLite + Gemini + Groq Vision) ---
@app.post("/detect-disease")
async def detect_disease(request: Request, city: str = Form("Patiala"), file: UploadFile = File(...)):
    check_rate_limit(request, "disease_scan", max_requests=10, window_seconds=60)
    try:
        image_bytes = await file.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Layer 1: Local Edge-TFLite Model Screening
        resized_img = pil_image.resize((160, 160))
        img_array = np.expand_dims(np.array(resized_img, dtype=np.float32), axis=0)

        in_idx = next(iter(input_details))['index']
        out_idx = next(iter(output_details))['index']

        interpreter.set_tensor(in_idx, img_array)
        interpreter.invoke()
        predictions = interpreter.get_tensor(out_idx).flatten()

        top_idx = int(np.argmax(predictions))
        tflite_conf = float(predictions[top_idx]) * 100
        raw_label = disease_labels[top_idx].replace("___", " - ").replace("_", " ")

        _, _, weather = get_weather(city)
        spray_advice = "⚠️ Abhi spray NA karein, barish ke chances hain." if "Rain" in weather else "✅ Mausam saaf hai, aap spray kar sakte hain."

        # Prepare compressed 512px image for Vision AI
        vision_img = pil_image.copy()
        vision_img.thumbnail((512, 512))
        buffered = io.BytesIO()
        vision_img.save(buffered, format="JPEG", quality=80)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        prompt = (
            "You are an expert agronomist from Punjab Agricultural University (PAU), Ludhiana. "
            "Carefully identify the exact crop (e.g., Wheat, Rice, Cotton, Tomato, Potato, Maize, Sugarcane) and any disease or pest. "
            "Return ONLY a JSON object with keys: "
            "'is_plant' (boolean), 'disease' (string, e.g., 'Wheat - Yellow/Stripe Rust' or 'Healthy Tomato Plant'), "
            "'confidence' (number 88-99), and 'treatment' (short 1-2 sentence practical remedy/fungicide recommended in Punjab). "
            "If it is NOT a plant/crop, set 'is_plant' to false."
        )

                # Layer 2: Google Gemini Vision
        last_err = ""
        if GEMINI_API_KEY:
            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}}
                    ]
                }],
                "generationConfig": {"responseMimeType": "application/json"}
            }
            host = "://googleapis.com"
            for model_name in ["gemini-3.5-flash-lite", "gemini-3.6-flash"]:
                try:
                    path = f"/v1beta/models/{model_name}:generateContent"
                    gemini_url = f"https://{host}{path}?key={GEMINI_API_KEY}"
                    raw_res = requests.post(gemini_url, json=payload, timeout=20)
                    if raw_res.status_code == 200:
                        res = raw_res.json()
                        if "candidates" in res:
                            first_cand = next(iter(res["candidates"]))
                            first_part = next(iter(first_cand["content"]["parts"]))
                            ai_data = json.loads(first_part["text"])

                            if not ai_data.get("is_plant", True):
                                return {"status": "uncertain", "message": "Yeh fasal ya paudhe ki photo nahi lag rahi. Kripya paudhe ki saaf photo upload karein.", "confidence": 0}

                            return {
                                "status": "success",
                                "engine": "CROPSURE Hybrid Vision + Edge-TFLite",
                                "disease": ai_data.get("disease", raw_label),
                                "confidence": ai_data.get("confidence", 96.0),
                                "treatment": ai_data.get("treatment", "Consult local PAU agriculture officer."),
                                "spray_advice": spray_advice,
                                "weather": weather
                            }
                    else:
                        last_err = f"Gemini {raw_res.status_code}"
                except Exception as ge:
                    last_err = str(ge)
                    continue

        # Layer 3: Ultra-Fast Groq Vision Backup (Qwen3 Multimodal)
        if GROQ_API_KEY:
            groq_host = "api.groq.com"
            groq_path = "/openai/v1/chat/completions"
            groq_url = f"https://{groq_host}{groq_path}"
            headers = {
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            }
            for groq_model in ["qwen/qwen3.8-27b", "qwen/qwen3.6-27b"]:
                try:
                    groq_payload = {
                        "model": groq_model,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                            ]
                        }],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.2
                    }
                    g_res = requests.post(groq_url, headers=headers, json=groq_payload, timeout=25)
                    if g_res.status_code == 200:
                        g_json = g_res.json()
                        content = next(iter(g_json["choices"]))["message"]["content"]
                        ai_data = json.loads(content)

                        if not ai_data.get("is_plant", True):
                            return {"status": "uncertain", "message": "Yeh fasal ya paudhe ki photo nahi lag rahi. Kripya paudhe ki saaf photo upload karein.", "confidence": 0}

                        return {
                            "status": "success",
                            "engine": "CROPSURE Hybrid Vision (Groq + TFLite)",
                            "disease": ai_data.get("disease", raw_label),
                            "confidence": ai_data.get("confidence", 95.0),
                            "treatment": ai_data.get("treatment", "Consult local PAU agriculture officer."),
                            "spray_advice": spray_advice,
                            "weather": weather
                        }
                    else:
                        last_err = f"Groq {g_res.status_code}: {g_res.text[:80]}"
                except Exception as gxe:
                    last_err = str(gxe)
                    continue

        return {
            "status": "uncertain",
            "message": f"AI server abhi busy hai ({last_err}). Kripya 10 second ruk kar dubara scan karein.",
            "confidence": round(tflite_conf, 2)
        }
    except Exception as e:
        return {"status": "uncertain", "message": f"Scan error: {str(e)}", "confidence": 0}
