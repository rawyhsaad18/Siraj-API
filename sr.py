import cv2
from ultralytics import YOLO
import time
from collections import Counter
import os
import platform
import threading

# =========================
# Cross-platform sound
# =========================
def play_alert():
    system = platform.system()
    try:
        if system == "Windows":
            import winsound
            winsound.Beep(1000, 500)
        elif system == "Darwin":
            threading.Thread(
                target=lambda: os.system("afplay /System/Library/Sounds/Ping.aiff"),
                daemon=True
            ).start()
        else:
            os.system("paplay /usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga")
    except Exception as e:
        print("Sound error:", e)

# =========================
# Load model
# =========================
model = YOLO("/Users/dani/Desktop/sr/best.pt")

counts = Counter()
cap    = cv2.VideoCapture(0)

if not cap.isOpened():
    raise Exception("Cannot open webcam")

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS,          30)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # ← يمنع تراكم الفريمات

w = int(cap.get(3))
h = int(cap.get(4))

out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    20, (w, h)
)

print("🚀 System started... press 1 or Q to exit")

last_alert_time = 0
alert_delay     = 2
frame_count     = 0
last_results    = []
victim_detected = False

# =========================
# Main loop
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count  += 1
    display_frame = frame.copy()

    # ── شغّل الموديل كل 3 فريمات ──────────
    if frame_count % 3 == 0:
        last_results    = model(frame, conf=0.6, verbose=False)
        victim_detected = False

        for r in last_results:
            for box in r.boxes:
                name = model.names[int(box.cls[0])]
                if name.lower() == "victim":
                    victim_detected = True

    # ── رسم النتائج ───────────────────────
    for r in last_results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            conf = float(box.conf[0])
            name = model.names[int(box.cls[0])]
            counts[name] += 1

            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                display_frame,
                f"{name} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

    # ── تنبيه صوتي ────────────────────────
    current_time = time.time()
    if victim_detected and current_time - last_alert_time > alert_delay:
        print("⚠️ Victim detected!")
        play_alert()
        last_alert_time = current_time

    # ── Overlay ───────────────────────────
    status       = "VICTIM DETECTED" if victim_detected else "Clear"
    status_color = (0, 0, 255)       if victim_detected else (0, 255, 0)

    cv2.putText(display_frame,
                f"Victim count: {counts['Victim']}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

    cv2.putText(display_frame, status,
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, status_color, 2)

    out.write(display_frame)
    cv2.imshow("YOLO Victim Detection", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 49 or key == ord('q'):
        break

# =========================
# Cleanup
# =========================
cap.release()
out.release()
cv2.destroyAllWindows()

print("\n====================")
print("FINAL REPORT")
print("====================")
print(f"Total Victim detections: {counts['Victim']}")