import os
import cv2

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
image = cv2.imread("data/street.png")
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def draw(boxes, name):
    result = image.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 220, 0), 2)
    print(name, len(boxes))
    cv2.imwrite(f"results/{name}.png", result)
    return result


for threshold in [0.0, 0.5, 1.5]:
    boxes, weights = hog.detectMultiScale(
        image, hitThreshold=threshold, winStride=(8, 8), padding=(8, 8), scale=1.05)
    result = draw(boxes, f"hog_{threshold}")
    if threshold == 0.0:
        cv2.imshow("HOG + SVM", result)

# Для порівняння на цьому самому фото застосовуємо каскад повної фігури.
body = cv2.CascadeClassifier("xml/haarcascade_fullbody.xml")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
draw(body.detectMultiScale(gray, 1.1, 5), "haar_body")
cv2.waitKey(0)
cv2.destroyAllWindows()
