import os
import cv2

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)

image = cv2.imread("data/group.png")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
face = cv2.CascadeClassifier("xml/haarcascade_frontalface_default.xml")

# Змінюємо по одному параметру та зберігаємо кожен результат.
for scale, neighbors in [(1.05, 2), (1.05, 5), (1.1, 5), (1.3, 5)]:
    result = image.copy()
    boxes = face.detectMultiScale(gray, scale, neighbors)
    for x, y, w, h in boxes:
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 220, 0), 2)
    print(f"scaleFactor={scale}, minNeighbors={neighbors}: {len(boxes)}")
    cv2.imwrite(f"results/faces_{scale}_{neighbors}.png", result)
    if scale == 1.05 and neighbors == 5:
        cv2.imshow("Faces", result)

# Додатковий приклад з іншим каскадом.
car = cv2.imread("data/car.jpg")
plate = cv2.CascadeClassifier("xml/haarcascade_russian_plate_number.xml")
plates = plate.detectMultiScale(cv2.cvtColor(car, cv2.COLOR_BGR2GRAY), 1.1, 4)
for x, y, w, h in plates:
    cv2.rectangle(car, (x, y), (x+w, y+h), (0, 220, 0), 4)
print("Plates:", len(plates))
cv2.imwrite("results/plate.jpg", car)
cv2.waitKey(0)
cv2.destroyAllWindows()
