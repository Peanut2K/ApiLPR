from ultralytics import YOLO
import cv2
import easyocr
from PIL import ImageFont, ImageDraw, Image
import numpy as np
import time

# load models
plate_model = YOLO("model/license_plate_detector.pt")
ocr = easyocr.Reader(['th', 'en'])

# โหลดฟอนต์ที่รองรับภาษาไทย
try:
    font = ImageFont.truetype("C:/Windows/Fonts/THSarabunNew.ttf", 40)
except:
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/tahoma.ttf", 30)
    except:
        font = ImageFont.load_default()

def put_thai_text(img, text, position, color=(0, 255, 0)):
    """ฟังก์ชันสำหรับแสดงข้อความภาษาไทยบนภาพ"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# เปิดกล้อง (0 = กล้องตัวแรก, 1 = กล้องตัวที่สอง)
cap = cv2.VideoCapture(1)

# ตั้งค่าความละเอียดกล้อง (ถ้าต้องการ)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ตัวแปรสำหรับลดการทำ OCR บ่อยเกินไป
last_ocr_time = 0
ocr_interval = 0.5  # ทำ OCR ทุก 0.5 วินาที
last_plate_text = ""

print("กด 'q' เพื่อออกจากโปรแกรม")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("ไม่สามารถอ่านภาพจากกล้องได้")
        break

    frame_count += 1
    current_time = time.time()

    # ตรวจจับป้ายทะเบียน
    results = plate_model(frame)
    
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            # วาดกรอบรอบป้ายทะเบียน
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # ตัดรูปป้ายทะเบียน
            plate_img = frame[y1:y2, x1:x2]
            
            # อ่านข้อความจากป้ายทะเบียน (ทำทุก 0.5 วินาทีเท่านั้น เพื่อลดการกระตุก)
            if plate_img.size > 0:
                if current_time - last_ocr_time >= ocr_interval:
                    text = ocr.readtext(plate_img, detail=0)
                    last_plate_text = "".join(text)
                    last_ocr_time = current_time
                    print(f"ตรวจพบ: {last_plate_text}")
                
                # แสดงผลข้อความล่าสุดบนหน้าจอ
                if last_plate_text:
                    frame = put_thai_text(frame, last_plate_text, (x1, y1 - 10), (0, 255, 0))

    # แสดงผลภาพ
    cv2.imshow('Camera Plate Reader - กด q เพื่อออก', frame)

    # กด 'q' เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ปิดกล้องและหน้าต่าง
cap.release()
cv2.destroyAllWindows()
