from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import cv2
import numpy as np
import io
from PIL import Image

# 1. إنشاء تطبيق الـ API
app = FastAPI()
# 2. تحميل الموديل (تأكدي أن ملف best.pt موجود في نفس المجلد على GitHub)
# غيرنا المسار من C:\Users... إلى اسم الملف مباشرة لأنه سيكون معه في السيرفر
try:
    model = YOLO("best.pt")
except Exception as e:
    print(f"Error loading model: {e}")

@app.get("/")
def home():
    return {"message": "SIRAJ API is Online and Running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # 3. استقبال الصورة من الموقع وتحويلها لصيغة يفهمها الموديل
        request_object_content = await file.read()
        image = Image.open(io.BytesIO(request_object_content)).convert("RGB")
        frame = np.array(image)
        
        # 4. تشغيل الذكاء الاصطناعي (YOLO)
        # استخدمنا conf=0.6 كما في كودك الأصلي
        results = model(frame, conf=0.6, verbose=False)[0]
        
        detections = []
        victim_detected = False

        # 5. استخراج البيانات (المربعات، الأسماء، الدقة)
        for box in results.boxes:
            name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            coords = box.xyxy[0].int().tolist()
            
            if name.lower() == "victim":
                victim_detected = True
                
            detections.append({
                "class": name,
                "confidence": round(conf, 2),
                "bbox": coords
            })

        # 6. إرجاع النتيجة للموقع
        return {
            "status": "success",
            "victim_detected": victim_detected,
            "total_detections": len(detections),
            "results": detections
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}

# ملاحظة لراوية: هذا الكود لا يحتاج cv2.imshow لأنه يعمل في الخلفية كـ API
