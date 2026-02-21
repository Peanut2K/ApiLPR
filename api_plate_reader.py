from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from ultralytics import YOLO
import easyocr
import cv2
import numpy as np
from typing import Optional, List
import io
import re
import mysql.connector
from datetime import datetime
import uuid
from fastapi.responses import StreamingResponse
import asyncio
import json


# Create FastAPI app
app = FastAPI(title="License Plate Reader API", version="1.0.0")

# Load models
plate_model = YOLO("model/license_plate_detector.pt")
ocr = easyocr.Reader(['th', 'en'])

# ===========================
# Database Configuration
# ===========================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'admin',
    'password': 'admin123',
    'database': 'smart_parking',
    'port': 3306
}

def get_db_connection():
    """Create and return database connection"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except mysql.connector.Error as err:
        print(f"Database connection error: {err}")
        raise HTTPException(status_code=500, detail="Database connection failed")

# ===========================
# Pydantic Models
# ===========================
class UltrasonicSensor(BaseModel):
    id: int
    status: str

class UpdateUltrasonicRequest(BaseModel):
    floor: int
    building: str
    ultrasonics: List[UltrasonicSensor]

class CreateTransactionRequest(BaseModel):
    license_plate: str
    building: Optional[str] = None

class CreateParkingSpotRequest(BaseModel):
    floor_id: int
    spot_number: str
    camera_url: Optional[str] = None

class UpdateParkingSpotStatusRequest(BaseModel):
    is_occupied: bool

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
            "POST /read-plate": "Upload image to read license plate",
            "POST /read-plate-multiple": "Upload image to read multiple license plates",
            "POST /parking-spots": "Create new parking spot",
            "GET /parking-spots": "Get parking spots with filters",
            "PUT /parking-spots/{id}": "Update parking spot status",
            "POST /update-ultrasonic": "Bulk update ultrasonic sensor data",
            "POST /create-transaction": "Create new parking transaction",
            "GET /transactions": "Get parking transactions"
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

# ===========================
# Parking Spots Endpoints
# ===========================

@app.post("/parking-spots")
async def create_parking_spot(data: CreateParkingSpotRequest):
    """
    Create a new parking spot
    
    Parameters:
    - floor_id: Floor ID (must exist in floors table)
    - spot_number: Spot identifier (e.g., A1-01)
    - camera_url: Camera URL (optional)
    
    Returns:
    - parking_spot_id: Created parking spot ID
    - spot_number: Spot identifier
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Check if floor exists
        cursor.execute("SELECT id FROM floors WHERE id = %s", (data.floor_id,))
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail=f"Floor ID {data.floor_id} not found")
        
        # Insert new parking spot
        query = """
            INSERT INTO parking_spots 
            (floor_id, spot_number, is_occupied, camera_url)
            VALUES (%s, %s, FALSE, %s)
        """
        
        cursor.execute(query, (data.floor_id, data.spot_number, data.camera_url))
        parking_spot_id = cursor.lastrowid
        
        conn.commit()
        cursor.close()
        conn.close()
        
        return JSONResponse(
            status_code=201,
            content={
                "status": "success",
                "message": "Parking spot created successfully",
                "parking_spot_id": parking_spot_id,
                "floor_id": data.floor_id,
                "spot_number": data.spot_number,
                "is_occupied": False
            }
        )
    
    except mysql.connector.Error as db_err:
        raise HTTPException(status_code=500, detail=f"Database error: {str(db_err)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/parking-spots")
async def get_parking_spots(
    floor_id: Optional[int] = None,
    is_occupied: Optional[bool] = None,
    spot_number: Optional[str] = None,
    limit: int = 100
):
    """
    Get parking spots with optional filters
    
    Parameters:
    - floor_id: Filter by floor ID (optional)
    - is_occupied: Filter by occupation status (optional)
    - spot_number: Filter by spot number (optional)
    - limit: Maximum number of results (default: 100)
    
    Returns:
    - parking_spots: List of parking spot records
    - count: Number of records returned
    - available_count: Number of available spots
    - occupied_count: Number of occupied spots
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Build query with filters
        query = """
            SELECT ps.*, f.floor_name 
            FROM parking_spots ps
            LEFT JOIN floors f ON ps.floor_id = f.id
            WHERE 1=1
        """
        params = []
        
        if floor_id is not None:
            query += " AND ps.floor_id = %s"
            params.append(floor_id)
        
        if is_occupied is not None:
            query += " AND ps.is_occupied = %s"
            params.append(is_occupied)
        
        if spot_number:
            query += " AND ps.spot_number LIKE %s"
            params.append(f"%{spot_number}%")
        
        query += " ORDER BY ps.floor_id, ps.spot_number LIMIT %s"
        params.append(limit)
        
        cursor.execute(query, params)
        parking_spots = cursor.fetchall()
        
        # Convert datetime to ISO format
        for spot in parking_spots:
            if spot.get('last_update'):
                spot['last_update'] = spot['last_update'].isoformat()
        
        # Count statistics
        available_count = sum(1 for spot in parking_spots if not spot['is_occupied'])
        occupied_count = sum(1 for spot in parking_spots if spot['is_occupied'])
        
        cursor.close()
        conn.close()
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "count": len(parking_spots),
                "available_count": available_count,
                "occupied_count": occupied_count,
                "parking_spots": parking_spots
            }
        )
    
    except mysql.connector.Error as db_err:
        raise HTTPException(status_code=500, detail=f"Database error: {str(db_err)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.put("/parking-spots/{spot_id}")
async def update_parking_spot_status(spot_id: int, data: UpdateParkingSpotStatusRequest):
    """
    Update parking spot status (typically from ultrasonic sensor)
    
    Parameters:
    - spot_id: Parking spot ID
    - is_occupied: Occupation status (true/false)
    
    Returns:
    - parking_spot_id: Updated parking spot ID
    - is_occupied: Current occupation status
    - last_update: Timestamp of last update
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Check if parking spot exists
        cursor.execute("SELECT id FROM parking_spots WHERE id = %s", (spot_id,))
        if not cursor.fetchone():
            raise HTTPException(status_code=404, detail=f"Parking spot ID {spot_id} not found")
        
        # Update parking spot status
        query = """
            UPDATE parking_spots 
            SET is_occupied = %s, last_update = NOW()
            WHERE id = %s
        """
        
        cursor.execute(query, (data.is_occupied, spot_id))
        
        # Get updated record
        cursor.execute(
            "SELECT id, spot_number, is_occupied, last_update FROM parking_spots WHERE id = %s",
            (spot_id,)
        )
        updated_spot = cursor.fetchone()
        
        conn.commit()
        cursor.close()
        conn.close()
        
        if updated_spot and updated_spot.get('last_update'):
            updated_spot['last_update'] = updated_spot['last_update'].isoformat()
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": "Parking spot status updated",
                "parking_spot": updated_spot
            }
        )
    
    except mysql.connector.Error as db_err:
        raise HTTPException(status_code=500, detail=f"Database error: {str(db_err)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/parking-spots")
async def create_parking_spots(data: UpdateUltrasonicRequest):
    """
    Update ultrasonic sensor data for parking spots
    
    Parameters:
    - floor: Floor number
    - building: Building identifier
    - ultrasonics: List of sensor data with id and status
    
    Returns:
    - status: Operation status
    - updated_count: Number of sensors updated
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        updated_count = 0
        for sensor in data.ultrasonics:
            # Update parking spot status based on ultrasonic sensor
            # Status could be "OCCUPIED" or "AVAILABLE"
            is_occupied = sensor.status.upper() == "OCCUPIED"
            
            # Update parking_spots table
            query = """
                UPDATE parking_spots 
                SET is_occupied = %s, last_update = NOW()
                WHERE id = %s
            """
            cursor.execute(query, (is_occupied, sensor.id))
            updated_count += cursor.rowcount
        
        conn.commit()
        cursor.close()
        conn.close()
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": f"Updated {updated_count} sensor(s)",
                "floor": data.floor,
                "building": data.building,
                "updated_count": updated_count,
                "timestamp": datetime.now().isoformat()
            }
        )
    
    except mysql.connector.Error as db_err:
        raise HTTPException(status_code=500, detail=f"Database error: {str(db_err)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/create-transaction")
async def create_transaction(data: CreateTransactionRequest):
    """
    Create a new parking transaction
    
    Parameters:
    - license_plate: Vehicle license plate number
    - building: Building/zone identifier (optional)
    
    Returns:
    - transaction_id: Created transaction ID
    - license_plate: License plate number
    - building: Building identifier
    - entry_time: Entry timestamp
    - qr_token: Generated QR token for payment
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Generate unique QR token
        qr_token = str(uuid.uuid4())
        
        # Insert new transaction
        query = """
            INSERT INTO transactions 
            (license_plate, building, entry_time, qr_token, status)
            VALUES (%s, %s, NOW(), %s, 'PARKED')
        """
        
        cursor.execute(query, (data.license_plate, data.building, qr_token))
        transaction_id = cursor.lastrowid
        
        # Get the created entry_time
        cursor.execute(
            "SELECT entry_time FROM transactions WHERE id = %s",
            (transaction_id,)
        )
        result = cursor.fetchone()
        entry_time = result[0] if result else None
        
        conn.commit()
        cursor.close()
        conn.close()
        
        return JSONResponse(
            status_code=201,
            content={
                "status": "success",
                "message": "Transaction created successfully",
                "transaction_id": transaction_id,
                "license_plate": data.license_plate,
                "building": data.building,
                "entry_time": entry_time.isoformat() if entry_time else None,
                "qr_token": qr_token,
                "parking_status": "PARKED"
            }
        )
    
    except mysql.connector.Error as db_err:
        raise HTTPException(status_code=500, detail=f"Database error: {str(db_err)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/transactions")
async def get_transactions(
    license_plate: Optional[str] = None,
    status: Optional[str] = None,
    building: Optional[str] = None,
    limit: int = 50
):
    """
    Get parking transactions with optional filters
    
    Parameters:
    - license_plate: Filter by license plate (optional)
    - status: Filter by status - PARKED or COMPLETED (optional)
    - building: Filter by building (optional)
    - limit: Maximum number of results (default: 50)
    
    Returns:
    - transactions: List of transaction records
    - count: Number of records returned
    """
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        
        # Build query with filters
        query = "SELECT * FROM transactions WHERE 1=1"
        params = []
        
        if license_plate:
            query += " AND license_plate LIKE %s"
            params.append(f"%{license_plate}%")
        
        if status:
            query += " AND status = %s"
            params.append(status.upper())
        
        if building:
            query += " AND building = %s"
            params.append(building)
        
        query += " ORDER BY entry_time DESC LIMIT %s"
        params.append(limit)
        
        cursor.execute(query, params)
        transactions = cursor.fetchall()
        
        # Convert datetime to ISO format
        for transaction in transactions:
            if transaction.get('entry_time'):
                transaction['entry_time'] = transaction['entry_time'].isoformat()
            if transaction.get('exit_time'):
                transaction['exit_time'] = transaction['exit_time'].isoformat()
        
        cursor.close()
        conn.close()
        
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "count": len(transactions),
                "transactions": transactions
            }
        )
    
    except mysql.connector.Error as db_err:
        raise HTTPException(status_code=500, detail=f"Database error: {str(db_err)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/parking-spots/stream")
async def stream_parking_spots(floor_id: Optional[int] = None):
    async def event_generator():
        while True:
            try:
                conn = get_db_connection()
                cursor = conn.cursor(dictionary=True)

                query = """
                    SELECT ps.*, f.floor_name
                    FROM parking_spots ps
                    LEFT JOIN floors f ON ps.floor_id = f.id
                    WHERE 1=1
                """
                params = []

                if floor_id is not None:
                    query += " AND ps.floor_id = %s"
                    params.append(floor_id)

                query += " ORDER BY ps.floor_id, ps.spot_number"
                cursor.execute(query, params)
                parking_spots = cursor.fetchall()

                for spot in parking_spots:
                    if spot.get('last_update'):
                        spot['last_update'] = spot['last_update'].isoformat()

                available_count = sum(1 for s in parking_spots if not s['is_occupied'])
                occupied_count = sum(1 for s in parking_spots if s['is_occupied'])

                cursor.close()
                conn.close()

                data = json.dumps({
                    "status": "success",
                    "count": len(parking_spots),
                    "available_count": available_count,
                    "occupied_count": occupied_count,
                    "parking_spots": parking_spots
                }, ensure_ascii=False)

                yield f"data: {data}\n\n"

            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

            await asyncio.sleep(3)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting License Plate Reader API...")
    print("📝 API Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
