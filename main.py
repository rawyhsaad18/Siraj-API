import os
import time
import base64
import threading
from io import BytesIO
from collections import Counter
from contextlib import asynccontextmanager

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import uvicorn

# =========================
# Global State
# =========================
model = None
detection_counts = Counter()
last_detection_time = 0
total_frames_processed = 0
start_time = time.time()


# =========================
# Lifespan (load model once)
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model_path = os.getenv("MODEL_PATH", "best.pt")
    print(f"📦 Loading model from: {model_path}")
    model = YOLO(model_path)
    print("✅ Model loaded successfully")
    yield
    print("🛑 Shutting down...")


# =========================
# App Setup
# =========================
app = FastAPI(
    title="Victim Detection API",
    description="Real-time victim detection using YOLOv8",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Helper: draw boxes on image
# =========================
def draw_boxes(image: np.ndarray, results) -> np.ndarray:
    display = image.copy()
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            conf = float(box.conf[0])
            name = model.names[int(box.cls[0])]
            color = (0, 0, 255) if name.lower() == "victim" else (0, 255, 0)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                display,
                f"{name} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2,
            )
    return display


# =========================
# Routes
# =========================

@app.get("/")
def root():
    return {
        "status": "running",
        "uptime_seconds": round(time.time() - start_time, 1),
        "total_frames_processed": total_frames_processed,
        "model_loaded": model is not None,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": model is not None}


@app.post("/detect")
async def detect(file: UploadFile = File(...), conf: float = 0.6, draw: bool = True):
    """
    Send an image → get back detection results (JSON).
    """
    global detection_counts, total_frames_processed

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Run inference
    results = model(frame, conf=conf, verbose=False)
    total_frames_processed += 1

    # Parse detections
    detections = []
    victim_detected = False

    for r in results:
        for box in r.boxes:
            name = model.names[int(box.cls[0])]
            conf_score = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            detection_counts[name] += 1
            if name.lower() == "victim":
                victim_detected = True
            detections.append({
                "label": name,
                "confidence": round(conf_score, 3),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })

    # Build response
    response = {
        "victim_detected": victim_detected,
        "total_detections": len(detections),
        "detections": detections,
        "counts": dict(detection_counts),
        "frame_id": total_frames_processed,
    }

    # Optionally return annotated image as base64
    if draw and detections:
        annotated = draw_boxes(frame, results)
        _, buffer = cv2.imencode(".jpg", annotated)
        response["annotated_image_base64"] = base64.b64encode(buffer).decode("utf-8")

    return JSONResponse(content=response)


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...), conf: float = 0.6):
    """
    Send an image → get back the ANNOTATED image (JPEG).
    """
    global total_frames_processed

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    results = model(frame, conf=conf, verbose=False)
    total_frames_processed += 1

    annotated = draw_boxes(frame, results)

    # Add status overlay
    victim_detected = any(
        model.names[int(b.cls[0])].lower() == "victim"
        for r in results for b in r.boxes
    )
    status = "VICTIM DETECTED" if victim_detected else "Clear"
    color = (0, 0, 255) if victim_detected else (0, 255, 0)
    cv2.putText(annotated, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    _, buffer = cv2.imencode(".jpg", annotated)
    return StreamingResponse(BytesIO(buffer.tobytes()), media_type="image/jpeg")


@app.get("/stats")
def stats():
    """Return cumulative detection statistics."""
    return {
        "total_frames_processed": total_frames_processed,
        "detection_counts": dict(detection_counts),
        "uptime_seconds": round(time.time() - start_time, 1),
    }


@app.delete("/stats/reset")
def reset_stats():
    """Reset counters."""
    global detection_counts, total_frames_processed
    detection_counts = Counter()
    total_frames_processed = 0
    return {"message": "Stats reset successfully"}


# =========================
# Entry Point
# =========================
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)