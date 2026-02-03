from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import easyocr
import cv2
import numpy as np
from typing import Optional
import io
import re

# Create FastAPI app
app = FastAPI(title="License Plate Reader API", version="1.0.0")

# Load models
plate_model = YOLO("model/license_plate_detector.pt")
ocr = easyocr.Reader(['th', 'en'])

def clean_plate_text(text):
    """Remove special characters from OCR results"""
    cleaned = re.sub(r'[^ก-ฺะ-๙a-zA-Z0-9\s]', '', text)
    return cleaned.strip()

@app.get("/")
def read_root():
    """Home page - Check API status"""
    return {
        "message": "License Plate Reader API",
        "status": "running",
        "endpoints": {
            "POST /read-plate": "Upload image to read license plate"
        }
    }

@app.post("/read-plate")
async def read_plate(file: UploadFile = File(...)):
    """
    Upload license plate image to read text
    
    Parameters:
    - file: Image file (JPG, PNG, etc.)
    
    Returns:
    - plate_text: Detected license plate text
    - confidence: Detection confidence score (if available)
    - status: Processing status
    """
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="ไฟล์ต้องเป็นรูปภาพเท่านั้น")
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="ไม่สามารถอ่านรูปภาพได้")
        
        # ลดขนาดรูปเพื่อเพิ่มความเร็ว (ลด resolution ลง)
        height, width = img.shape[:2]
        if width > 1280:  # ถ้ากว้างกว่า 1280px ให้ปรับลง
            scale = 1280 / width
            img = cv2.resize(img, (1280, int(height * scale)))

        results = plate_model(img)
        
        if len(results[0].boxes) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "status": "no_plate_detected",
                    "plate_text": None,
                    "message": "No license plate detected in image"
                }
            )
        
        # If plate detected, crop and perform OCR
        best_confidence = 0
        best_plate_text = ""
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            
            # Crop license plate
            plate_img = img[y1:y2, x1:x2]
            
            if plate_img.size > 0:
                # Read text with OCR
                text_results = ocr.readtext(plate_img, detail=0)
                plate_text = "".join(text_results)
                # Clean unwanted characters
                plate_text = clean_plate_text(plate_text)
                
                # Select plate with highest confidence
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_plate_text = plate_text
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "plate_text": best_plate_text,
                "confidence": round(best_confidence, 2),
                "message": "License plate read successfully"
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error occurred: {str(e)}")

@app.post("/read-plate-multiple")
async def read_plate_multiple(file: UploadFile = File(...)):
    """
    Upload image with multiple license plates to read all of them
    
    Parameters:
    - file: Image file (JPG, PNG, etc.)
    
    Returns:
    - plates: List of all detected license plates
    """
    
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="ไฟล์ต้องเป็นรูปภาพเท่านั้น")
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="ไม่สามารถอ่านรูปภาพได้")
        
        results = plate_model(img)
        
        if len(results[0].boxes) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "status": "no_plate_detected",
                    "plates": [],
                    "count": 0,
                    "message": "No license plate detected in image"
                }
            )
        
        # Read all license plates
        plates = []
        for idx, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            
            plate_img = img[y1:y2, x1:x2]
            
            if plate_img.size > 0:
                text_results = ocr.readtext(plate_img, detail=0)
                plate_text = "".join(text_results)
                
                plates.append({
                    "id": idx + 1,
                    "plate_text": plate_text,
                    "confidence": round(confidence, 2),
                    "position": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }
                })
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "plates": plates,
                "count": len(plates),
                "message": f"Found {len(plates)} license plate(s)"
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"เกิดข้อผิดพลาด: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting License Plate Reader API...")
    print("📝 API Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
