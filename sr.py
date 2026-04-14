import cv2
import requests
import time
from collections import Counter
import os
import platform
import threading

# =========================
# 1. التنبيه الصوتي (نفس كودك الأصلي)
# =========================
def play_alert():
    system_name = platform.system()
    try:
        if system_name == "Windows":
            import winsound
            winsound.Beep(1000, 500)
        elif system_name == "Darwin":
            threading.Thread(target=lambda: os.system("afplay /System/Library/Sounds/Ping.aiff"), daemon=True).start()
        else:
            os.system("paplay /usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga")
    except Exception as e:
        print("Sound error:", e)

# =========================
# 2. إعدادات السيرفر (Render)
# =========================
# الرابط حقك اللي صار Live
API_URL = "https://siraj-api.render.com/predict"

def get_prediction(frame):
    # تحويل الصورة لصيغة يرسلها السيرفر
    _, img_encoded = cv2.imencode('.jpg', frame)
    files = {'file': ('image.jpg', img_encoded.tobytes(), 'image/jpeg')}
    try:
        # نرسل الصورة للرابط وننتظر الرد
        response = requests.post(API_URL, files=files, timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"Connection Error: {e}")
    return None

# =========================
# 3. إعدادات الكاميرا
# =========================
counts = Counter()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise Exception("Cannot open webcam")

print("🚀 System started... Connecting to SIRAJ Cloud API")

last_alert_time = 0
alert_delay = 2
frame_count = 0
last_detections = [] # هذا بديل model
victim_detected = False

# =========================
# 4. الحلقة الرئيسية (Loop)
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    display_frame = frame.copy()

    # نطلب التحليل من السيرفر كل 5 فريمات عشان ما يثقل النت
    if frame_count % 5 == 0:
        data = get_prediction(frame)
        if data and "detections" in data:
            
            last_detections = data["detections"]
            # نتأكد إذا فيه غريق (victim) في النتائج
            victim_detected = any(d['class'].lower() == 'victim' for d in last_detections)
            if victim_detected:
                counts['victim'] += 1

    # رسم المربعات بناءً على البيانات اللي جت من السيرفر
   # ابحثي عن هذا الجزء واستبدليه بالكامل
    for det in last_detections:
        x1, y1, x2, y2 = det['box']
        name = det['class']
        
        # 1. المربع الأحمر (السماكة 3 عشان يبان بوضوح)
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)        
        # 2. كتابة كلمة VICTIM فوق المربع بالأحمر
        cv2.putText(display_frame, "VICTIM", (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        
        # 3. تحديث العداد
    # التنبيه الصوتي إذا فيه غريق
    current_time = time.time()
    if victim_detected and current_time - last_alert_time > alert_delay:
        print("⚠️ Victim detected via SIRAJ Cloud!")
        play_alert()
        last_alert_time = current_time

    # عرض البيانات والتصميم البسيط على الكاميرا
    status = "VICTIM DETECTED" if victim_detected else "Clear"
    status_color = (0, 0, 255) if victim_detected else (0, 255, 0)
    
    cv2.putText(display_frame, f"Victim count: {counts['victim']}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(display_frame, status, (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    cv2.imshow("SIRAJ Cloud Detection", display_frame)

    # اضغطي Q للخروج
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()