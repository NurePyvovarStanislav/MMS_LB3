import os
import sys
import cv2
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("dataset", exist_ok=True)
os.makedirs("results", exist_ok=True)
face = cv2.CascadeClassifier("xml/haarcascade_frontalface_default.xml")
camera = "cam" in sys.argv
cap = cv2.VideoCapture(0 if camera else "data/face.mp4")
if not cap.isOpened():
    raise SystemExit("Cannot open video or camera")


def get_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = face.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
    if len(boxes) == 0:
        return None, None
    x, y, w, h = max(boxes, key=lambda box: box[2])
    crop = cv2.resize(gray[y:y+h, x:x+w], (120, 120))
    return crop, (x, y, w, h)


def recognize(frame, crop, box):
    label, distance = model.predict(crop)
    name = f"ID {label}" if distance <= 80 else "Unknown"
    x, y, w, h = box
    color = (0, 220, 0) if name != "Unknown" else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    cv2.putText(frame, f"{name}  {distance:.1f}", (x, max(20, y-6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return name, distance


samples = []
model = cv2.face.LBPHFaceRecognizer_create()
number = tested = accepted = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    number += 1
    crop, box = get_face(frame)
    if len(samples) < 30:
        if crop is not None and number % 3 == 0:
            samples.append(crop)
            cv2.imwrite(f"dataset/user.1.{len(samples)}.png", crop)
        cv2.putText(frame, f"Samples: {len(samples)}/30", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
        if len(samples) == 30:
            model.train(samples, np.ones(30, dtype=np.int32))
            model.write("model.yml")
            print("Model saved. Training finished at frame", number)
    elif crop is not None:
        name, distance = recognize(frame, crop, box)
        tested += 1
        if name == "ID 1":
            accepted += 1
        if not camera and number in (100, 130):
            print(f"Frame {number}: {name}, distance={distance:.1f}")
            cv2.imwrite(f"results/lbph_{number}.jpg", frame)

    cv2.imshow("LBPH", frame)
    if cv2.waitKey(1 if camera else 45) & 255 == 27:
        break

cap.release()
cv2.destroyAllWindows()
print(f"ID 1: {accepted}/{tested} test faces")
if len(samples) == 30 and not camera:
    other = cv2.imread("data/other.png")
    crop, box = get_face(other)
    if crop is not None:
        name, distance = recognize(other, crop, box)
        print(f"Other: {name}, distance={distance:.1f}")
        cv2.imwrite("results/other.png", other)
