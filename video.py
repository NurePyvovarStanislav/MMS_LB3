import os
import sys
import cv2

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
face = cv2.CascadeClassifier("xml/haarcascade_frontalface_default.xml")
eye = cv2.CascadeClassifier("xml/haarcascade_eye.xml")
camera = "cam" in sys.argv
cap = cv2.VideoCapture(0 if camera else "data/face.mp4")
if not cap.isOpened():
    raise SystemExit("Cannot open video or camera")

total = found = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    total += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = face.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
    if len(boxes) > 0:
        found += 1

    for x, y, w, h in boxes:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 0), 2)
        # Очі шукаємо тільки у верхній частині обличчя.
        roi = gray[y:y+2*h//3, x:x+w]
        for a, b, ew, eh in eye.detectMultiScale(roi, 1.1, 5):
            cv2.rectangle(frame, (x+a, y+b), (x+a+ew, y+b+eh), (255, 90, 0), 2)

    if not camera and total in (50, 89):
        cv2.imwrite(f"results/frame_{total}.jpg", frame)
    cv2.imshow("Face and eyes", frame)
    if cv2.waitKey(1 if camera else 45) & 255 == 27:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Frames with a face: {found}/{total}")