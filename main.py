import os
import io
import threading
import numpy as np
import tensorflow as tf

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="SNAIL-SCAN AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

snail_model = None
parasite_model = None
predict_lock = threading.Lock()

SNAIL_CLASSES = [
    "Indoplanorbis exustus",
    "Melanoides tuberculata",
    "Pomacea canaliculata",
    "Radix rubiginosa",
]

PARASITE_CLASSES = [
    "Echinostome",
    "Strigea Cercaria",
    "Virgulate Xiphidiocercaria",
]

@app.on_event("startup")
def load_models():
    global snail_model, parasite_model

    snail_path = os.path.join(
        BASE_DIR, "SNAIL_SCAN_MODEL_BERSIH_FINAL.keras"
    )
    parasite_path = os.path.join(
        BASE_DIR, "E-Parasite_CNN_Optimasi.keras"
    )

    snail_model = tf.keras.models.load_model(snail_path)
    parasite_model = tf.keras.models.load_model(parasite_path)

@app.get("/")
def home():
    return {"message": "SNAIL-SCAN AI Backend aktif"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "snail_model_loaded": snail_model is not None,
        "parasite_model_loaded": parasite_model is not None,
    }

async def prepare_image(file: UploadFile):
    content = await file.read()

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File terlalu besar")

    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
        image = image.resize((224, 224))
        array = np.asarray(image, dtype=np.float32)
        return np.expand_dims(array, axis=0)
    except Exception:
        raise HTTPException(status_code=400, detail="Gambar tidak valid")

def get_result(model, image, labels):
    with predict_lock:
        predictions = model.predict(image, verbose=0)[0]

    index = int(np.argmax(predictions))

    return {
        "prediction": labels[index],
        "confidence": float(predictions[index]),
        "all_scores": {
            labels[i]: float(predictions[i])
            for i in range(len(labels))
        },
        "warning": "Hasil AI bersifat eksperimental, bukan diagnosis."
    }

@app.post("/predict/snail")
async def predict_snail(file: UploadFile = File(...)):
    if snail_model is None:
        raise HTTPException(status_code=503, detail="Model siput belum tersedia")

    image = await prepare_image(file)
    return get_result(snail_model, image, SNAIL_CLASSES)

@app.post("/predict/parasite")
async def predict_parasite(file: UploadFile = File(...)):
    if parasite_model is None:
        raise HTTPException(status_code=503, detail="Model parasit belum tersedia")

    image = await prepare_image(file)
    return get_result(parasite_model, image, PARASITE_CLASSES)
