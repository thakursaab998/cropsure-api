import io
import os
import json
import base64
import joblib
import requests
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="CROPSURE AI - Punjab Smart Farming API", version="2.6")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
        "hybrid_vision_active": bool(GEMINI_API_KEY)
    }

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
def recommend_crop(data: CropInput):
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
def recommend_fertilizer(data: FertilizerInput):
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
def predict_yield(data: YieldInput):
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

# --- 4. HYBRID LEAF & PLANT DISEASE DETECTION (TFLite + Fast Gemini Fallback) ---
@app.post("/detect-disease")
async def detect_disease(city: str = Form("Patiala"), file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Step A: Local TFLite Model
        resized_img = pil_image.resize((160, 160))
        img_array = np.expand_dims(np.array(resized_img, dtype=np.float32), axis=0)

        in_idx = next(iter(input_details))['index']
        out_idx = next(iter(output_details))['index']

        interpreter.set_tensor(in_idx, img_array)
        interpreter.invoke()
        predictions = interpreter.get_tensor(out_idx).flatten()

        top_idx = int(np.argmax(predictions))
        confidence = float(predictions[top_idx]) * 100
        raw_label = disease_labels[top_idx].replace("___", " - ").replace("_", " ")

        _, _, weather = get_weather(city)
        spray_advice = "⚠️ Abhi spray NA karein, barish ke chances hain." if "Rain" in weather else "✅ Mausam saaf hai, aap spray kar sakte hain."

        if confidence >= 92.0:
            return {
                "status": "success",
                "engine": "CROPSURE Edge-TFLite Model",
                "disease": raw_label,
                "confidence": round(confidence, 2),
                "treatment": "Use recommended fungicide/pesticide as per Punjab Agricultural University (PAU) guidelines.",
                "spray_advice": spray_advice,
                "weather": weather
            }

        # Step B: Gemini Vision Fallback (Fast 512px + Auto-Retry + 35s Timeout)
        if GEMINI_API_KEY:
            vision_img = pil_image.copy()
            vision_img.thumbnail((512, 512))
            buffered = io.BytesIO()
            vision_img.save(buffered, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

            prompt = (
                "You are an expert agronomist from Punjab Agricultural University (PAU). "
                "Analyze this crop/plant image. Return a JSON object with keys: "
                "'is_plant' (boolean), 'disease' (string, e.g., 'Healthy Tomato Plant' or 'Wheat - Yellow Rust'), "
                "'confidence' (number 85-99), and 'treatment' (short 1-sentence practical remedy in simple English/Hinglish). "
                "If it is NOT a plant/crop, set 'is_plant' to false."
            )
            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}}
                    ]
                }],
                "generationConfig": {
                    "responseMimeType": "application/json"
                }
            }

            host = "generativelanguage.googleapis.com"
            last_error = "Model busy"
            for model_name in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]:

                try:
                    path = f"/v1beta/models/{model_name}:generateContent"
                    gemini_url = f"https://{host}{path}?key={GEMINI_API_KEY}"
                    raw_res = requests.post(gemini_url, json=payload, timeout=35)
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
                                "engine": f"CROPSURE Hybrid Vision ({model_name})",
                                "disease": ai_data.get("disease", raw_label),
                                "confidence": ai_data.get("confidence", 94.0),
                                "treatment": ai_data.get("treatment", "Consult local agriculture officer."),
                                "spray_advice": spray_advice,
                                "weather": weather
                            }
                    last_error = f"HTTP {raw_res.status_code}"
                except Exception as loop_err:
                    last_error = str(loop_err)
                    continue

            return {"status": "uncertain", "message": f"Server busy ({last_error}), kripya 5 second baad dobara try karein.", "confidence": round(confidence, 2)}

        return {
            "status": "uncertain",
            "message": "Patte ki photo saaf nahi hai. Kripya ek patte ki kareeb se saaf photo lein.",
            "confidence": round(confidence, 2)
        }
    except Exception as e:
        return {"status": "uncertain", "message": f"Scan error: {str(e)}", "confidence": 0}
