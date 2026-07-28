# main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import time

from src.prediction import predict_single

app = FastAPI(title="UrbanSound8K Classifier API")
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static", html=True), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()
UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/uptime")
def uptime():
    return {"uptime_seconds": time.time() - START_TIME}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    result = predict_single(temp_path)
    return result

@app.post("/upload")
async def upload_bulk(files: list[UploadFile] = File(...)):
    saved = []
    for file in files:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved.append(file.filename)
    return {"saved_files": saved, "count": len(saved)}
from fastapi import BackgroundTasks
import numpy as np
from src.preprocessing import preprocess_single_file
from src.prediction import build_model, WEIGHTS_PATH, reload_weights

RETRAIN_STATUS = {"status": "idle", "message": ""}

def retrain_model():
    global RETRAIN_STATUS
    RETRAIN_STATUS = {"status": "running", "message": "Preprocessing uploaded data..."}

    upload_files = [f for f in os.listdir(UPLOAD_DIR) if f.endswith('.wav')]
    if len(upload_files) == 0:
        RETRAIN_STATUS = {"status": "error", "message": "No uploaded files found to retrain on."}
        return

    X_new, y_new = [], []
    for fname in upload_files:
        try:
            class_id = int(fname.split('-')[1])
            path = os.path.join(UPLOAD_DIR, fname)
            processed = preprocess_single_file(path)
            X_new.append(processed[0])
            y_new.append(class_id)
        except Exception:
            continue

    if len(X_new) == 0:
        RETRAIN_STATUS = {"status": "error", "message": "No valid labeled files could be processed."}
        return

    X_new = np.array(X_new)
    y_new = np.array(y_new)

    RETRAIN_STATUS = {"status": "running", "message": f"Retraining on {len(X_new)} samples..."}

    model = build_model()
    model.load_weights(WEIGHTS_PATH)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    model.fit(X_new, y_new, epochs=3, batch_size=8, verbose=0)
    model.save_weights(WEIGHTS_PATH)
    reload_weights()

    RETRAIN_STATUS = {"status": "complete", "message": f"Retrained on {len(X_new)} samples and saved."}

@app.post("/retrain")
def trigger_retrain(background_tasks: BackgroundTasks):
    background_tasks.add_task(retrain_model)
    return {"message": "Retraining started in background", "status": "running"}

@app.get("/retrain/status")
def retrain_status():
    return RETRAIN_STATUS
