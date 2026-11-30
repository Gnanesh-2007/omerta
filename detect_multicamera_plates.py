import os
import cv2
import csv
import re
import numpy as np

# ============================================================
# OMERTA - MULTI-CAMERA LICENSE PLATE DETECTION
# Dual Engine: YOLOv8 Deep Learning with Contour Fallback
# ============================================================

INPUT_DIR = os.path.join(
    os.getcwd(),
    "best_multicamera_frames"
)

OUTPUT_DIR = os.path.join(
    os.getcwd(),
    "multicamera_plate_detections"
)

CSV_FILE = os.path.join(
    os.getcwd(),
    "multicamera_plate_results.csv"
)

MODEL_PATH = os.path.join(
    os.getcwd(),
    "license_plate.pt"
)

# Detection parameters
YOLO_CONFIDENCE = 0.25
PADDING_RATIO_X = 0.08  # 8% horizontal context padding
PADDING_RATIO_Y = 0.12  # 12% vertical context padding

MIN_PLATE_WIDTH = 20
MIN_PLATE_HEIGHT = 10
MAX_PLATE_WIDTH_RATIO = 0.95
MAX_PLATE_HEIGHT_RATIO = 0.65

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# INITIALIZE YOLO DETECTOR
# ============================================================

yolo_model = None
if os.path.exists(MODEL_PATH):
    try:
        from ultralytics import YOLO
        yolo_model = YOLO(MODEL_PATH)
        print(f"YOLO License Plate Detector loaded from: {MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Could not load YOLO model ({e}). Using contour detection fallback.")
else:
    print(f"Notice: {MODEL_PATH} not found. Using contour detection engine.")


# ============================================================
# CONTOUR-BASED PLATE DETECTION FALLBACK
# ============================================================

def detect_plate_candidates_contour(image):
    """
    Fallback edge and contour detection for vehicle crops when YOLO is not active.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    equalized = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)
    edges = cv2.Canny(blurred, 80, 180)

    # Morphological closing to connect plate borders
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    img_h, img_w = gray.shape

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w < MIN_PLATE_WIDTH or h < MIN_PLATE_HEIGHT:
            continue
        if w > img_w * MAX_PLATE_WIDTH_RATIO or h > img_h * MAX_PLATE_HEIGHT_RATIO:
            continue

        aspect_ratio = w / float(h)
        if aspect_ratio < 1.4 or aspect_ratio > 8.0:
            continue

        area = w * h
        contour_area = cv2.contourArea(contour)
        if contour_area <= 0:
            continue

        rectangularity = contour_area / float(area)
        if rectangularity < 0.20:
            continue

        score = (aspect_ratio * 0.5) + (rectangularity * 5.0) + min(w / 100.0, 2.0)
        candidates.append({
            "box": (x, y, x + w, y + h),
            "confidence": min(score / 10.0, 0.90),
            "engine": "contour"
        })

    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    return candidates


# ============================================================
# HYBRID PLATE DETECTOR
# ============================================================

def detect_plates_in_image(image):
    """
    Detects plates using YOLOv8 if available, falling back to morphological contours.
    """
    detections = []
    img_h, img_w = image.shape[:2]

    if yolo_model is not None:
        try:
            results = yolo_model.predict(
                source=image,
                conf=YOLO_CONFIDENCE,
                imgsz=640,
                verbose=False
            )
            if results and len(results[0].boxes) > 0:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    w = x2 - x1
                    h = y2 - y1
                    if w >= MIN_PLATE_WIDTH and h >= MIN_PLATE_HEIGHT:
                        detections.append({
                            "box": (x1, y1, x2, y2),
                            "confidence": conf,
                            "engine": "yolo"
                        })
        except Exception as e:
            pass

    # If YOLO didn't find anything or wasn't loaded, try contour engine
    if not detections:
        contour_results = detect_plate_candidates_contour(image)
        detections.extend(contour_results)

    return detections


# ============================================================
# FILENAME PARSING
# ============================================================

def parse_source_filename(filename):
    match = re.search(
        r"vehicle_(\d+)_S(\d+)_c(\d+)_frame_(\d+)",
        filename,
        re.IGNORECASE
    )
    if not match:
        return None

    v_id = int(match.group(1))
    scen = "S" + match.group(2)
    cam = "c" + match.group(3)
    frame = int(match.group(4))
    return v_id, scen, cam, frame


# ============================================================
# MAIN DETECTION PIPELINE
# ============================================================

def run_multicamera_plate_detection():
    print("=" * 70)
    print("OMERTA - MULTI-CAMERA LICENSE PLATE DETECTION")
    print("=" * 70)
    print(f"Input Directory:  {INPUT_DIR}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Output CSV:       {CSV_FILE}")
    print()

    if not os.path.exists(INPUT_DIR):
        print(f"ERROR: Input directory {INPUT_DIR} does not exist!")
        return 0

    all_frame_paths = []
    for root, _, files in os.walk(INPUT_DIR):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                all_frame_paths.append(os.path.join(root, f))

    all_frame_paths.sort()
    print(f"Total vehicle frames found: {len(all_frame_paths)}")
    print("-" * 70)

    csv_rows = []
    total_plates_saved = 0

    for idx, frame_path in enumerate(all_frame_paths, 1):
        filename = os.path.basename(frame_path)
        parsed = parse_source_filename(filename)
        if not parsed:
            continue

        v_id, scen, cam, frame_num = parsed
        image = cv2.imread(frame_path)
        if image is None:
            continue

        img_h, img_w = image.shape[:2]
        detections = detect_plates_in_image(image)

        for p_idx, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det["box"]
            conf = det["confidence"]
            engine = det["engine"]

            # Add protective context padding
            w = x2 - x1
            h = y2 - y1
            pad_x = int(w * PADDING_RATIO_X)
            pad_y = int(h * PADDING_RATIO_Y)

            px1 = max(0, x1 - pad_x)
            py1 = max(0, y1 - pad_y)
            px2 = min(img_w, x2 + pad_x)
            py2 = min(img_h, y2 + pad_y)

            crop = image[py1:py2, px1:px2]
            if crop.size == 0 or crop.shape[1] < MIN_PLATE_WIDTH or crop.shape[0] < MIN_PLATE_HEIGHT:
                continue

            crop_name = f"vehicle_{v_id}_{scen}_{cam}_frame_{frame_num:06d}_plate_{p_idx}.jpg"
            dest_dir = os.path.join(OUTPUT_DIR, f"vehicle_{v_id}", f"{scen}_{cam}")
            os.makedirs(dest_dir, exist_ok=True)
            crop_path = os.path.join(dest_dir, crop_name)

            cv2.imwrite(crop_path, crop)
            total_plates_saved += 1

            csv_rows.append({
                "Vehicle_ID": v_id,
                "Scenario": scen,
                "Camera": cam,
                "Frame": frame_num,
                "Plate_Index": p_idx,
                "Confidence": round(conf, 3),
                "Engine": engine,
                "Width": crop.shape[1],
                "Height": crop.shape[0],
                "Crop_Path": crop_path
            })

        if idx % 200 == 0 or idx == len(all_frame_paths):
            print(f"Processed [{idx}/{len(all_frame_paths)}] frames... Saved {total_plates_saved} plate crops.")

    # Save metadata CSV
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Vehicle_ID", "Scenario", "Camera", "Frame",
                "Plate_Index", "Confidence", "Engine", "Width",
                "Height", "Crop_Path"
            ]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("=" * 70)
    print("DETECTION COMPLETE")
    print(f"Frames processed: {len(all_frame_paths)}")
    print(f"Plate crops saved: {total_plates_saved}")
    print(f"CSV index written: {CSV_FILE}")
    print("=" * 70)
    return total_plates_saved


if __name__ == "__main__":
    run_multicamera_plate_detection()