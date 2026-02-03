from ultralytics import YOLO
import cv2
import easyocr

# load models
plate_model = YOLO("model/license_plate_detector.pt")
ocr = easyocr.Reader(['th','en'])

def read_plate(image_path):
    img = cv2.imread(image_path)

    # 1. detect plate
    results = plate_model(img)
    if len(results[0].boxes) == 0:
        return None

    # 2. crop plate
    x1, y1, x2, y2 = map(int, results[0].boxes.xyxy[0])
    plate_img = img[y1:y2, x1:x2]

    # 3. OCR
    text = ocr.readtext(plate_img, detail=0)

    return "".join(text)

# test
plate_text = read_plate("test2.webp")
print(plate_text)
