import io
import json
import joblib
import requests
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="CROPSURE AI Master API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sabhi files ek hi folder mein hongi isliye seedha filename likha hai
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

WEATHER_API_KEY = "YOUR_OPENWEATHER_API_KEY"

def get_weather(city: str):
    try:
        url = f"http://openweathermap.org{city}&appid={WEATHER_API_KEY}&units=metric"
        res = requests.get(url, timeout=3).json()
        return res["main"]["temp"], res["main"]["humidity"], res["weather"][0]["main"]
    except:
        return 26.0, 65.0, "Clear"

@app.get("/")
def home():
    return {"status": "CROPSURE AI Live & Running!", "models_loaded": 4}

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
    pred = crop_model.predict([[data.N, data.P, data.K, temp, hum, data.ph, data.rainfall]])[0]
    return {"recommended_crop": str(pred).capitalize(), "weather_used": {"city": data.city, "temperature": temp, "humidity": hum, "condition": condition}}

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
        soil_enc = le_soil.transform([data.soil_type])[0]
        crop_enc = le_crop.transform([data.crop_type])[0]
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Supported soils: {list(le_soil.classes_)}, crops: {list(le_crop.classes_)}")
    pred_idx = fert_model.predict([[data.temperature, data.humidity, data.moisture, soil_enc, crop_enc, data.nitrogen, data.potassium, data.phosphorous]])[0]
    return {"recommended_fertilizer": str(le_fert.inverse_transform([pred_idx])[0])}

class YieldInput(BaseModel):
    crop: str
    season: str
    state: str
    area: float
    rainfall: float
    fertilizer: float
    pesticide: float

@app.post("/predict-yield")
def predict_yield(data: YieldInput):
    cat_enc = yield_encoder.transform([[data.crop, data.season, data.state]])[0]
    pred_yield = yield_model.predict([list(cat_enc) + [data.area, data.rainfall, data.fertilizer, data.pesticide]])[0]
    return {"predicted_yield_per_hectare": round(float(pred_yield), 2), "total_expected_production": round(float(pred_yield * data.area), 2), "unit": "tonnes"}

@app.post("/detect-disease")
async def detect_disease(city: str = Form("Patiala"), file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((160, 160))
    img_array = np.expand_dims(np.array(image, dtype=np.float32), axis=0)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    top_idx = int(np.argmax(predictions))
    confidence = float(predictions[top_idx]) * 100
    if confidence < 70.0:
        return {"status": "uncertain", "message": "Patte ki photo saaf nahi hai. Kripya dobara photo lein.", "confidence": round(confidence, 2)}
    raw_label = disease_labels[top_idx].replace("___", " - ").replace("_", " ")
    _, _, weather = get_weather(city)
    spray_advice = "⚠️ Abhi spray NA karein, barish ke chances hain." if "Rain" in weather else "✅ Mausam saaf hai, aap spray kar sakte hain."
    return {"status": "success", "disease": raw_label, "confidence": round(confidence, 2), "spray_advice": spray_advice, "weather": weather}
