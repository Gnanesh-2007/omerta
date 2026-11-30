from ultralytics import YOLO
import cv2
import os
import csv
import re
import pytesseract
from collections import defaultdict, Counter

# ==================================================
# PATHS
# ==================================================

INPUT_DIR = "best_vehicle_frames"
OUTPUT_DIR = "plate_ocr"
CSV_FILE = "vehicle_plate_results.csv"

MODEL_FILE = "license_plate.pt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# TESSERACT
# ==================================================

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# ==================================================
# LOAD MODEL
# ==================================================

print("Loading license plate model...")

model = YOLO(MODEL_FILE)

# ==================================================
# GET VEHICLE IMAGES
# ==================================================

files = [
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Vehicle images:", len(files))
print()

# ==================================================
# STORE OCR RESULTS BY VEHICLE ID
# ==================================================

vehicle_results = defaultdict(list)

# ==================================================
# CLEAN OCR TEXT
# ==================================================

def clean_text(text):

    text = text.upper()

    # Remove spaces, punctuation, etc.
    text = re.sub(r"[^A-Z0-9]", "", text)

    # Ignore extremely short garbage
    if len(text) < 3:
        return ""

    return text


# ==================================================
# OCR FUNCTION
# ==================================================

def run_ocr(plate):

    readings = []

    # ------------------------------
    # Resize
    # ------------------------------

    enlarged = cv2.resize(
        plate,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC
    )

    # ------------------------------
    # Grayscale
    # ------------------------------

    gray = cv2.cvtColor(
        enlarged,
        cv2.COLOR_BGR2GRAY
    )

    # ------------------------------
    # Different preprocessing methods
    # ------------------------------

    images = []

    images.append(gray)

    # OTSU
    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    images.append(otsu)

    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    images.append(adaptive)

    # Inverted OTSU
    _, inv = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    images.append(inv)

    # ------------------------------
    # OCR each version
    # ------------------------------

    for img in images:

        for psm in [6, 7, 8, 13]:

            text = pytesseract.image_to_string(
                img,
                config=(
                    f"--psm {psm} "
                    "-c tessedit_char_whitelist="
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                )
            )

            text = clean_text(text)

            if text:
                readings.append(text)

    return readings


# ==================================================
# PROCESS IMAGES
# ==================================================

for i, filename in enumerate(files, 1):

    path = os.path.join(INPUT_DIR, filename)

    image = cv2.imread(path)

    if image is None:
        continue

    # ------------------------------------------------
    # Extract vehicle ID from filename
    #
    # Example:
    # ID_168_frame_000772_area_74613.jpg
    # ------------------------------------------------

    match = re.search(
        r"ID_(\d+)",
        filename
    )

    if not match:
        continue

    vehicle_id = int(match.group(1))

    # ------------------------------------------------
    # Detect plates
    # ------------------------------------------------

    results = model.predict(
        source=image,
        conf=0.10,
        imgsz=1920,
        verbose=False
    )

    result = results[0]

    best_conf = 0
    best_plate = None

    # ------------------------------------------------
    # Find best plate
    # ------------------------------------------------

    for box in result.boxes:

        confidence = float(box.conf[0])

        x1, y1, x2, y2 = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
        )

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        plate = image[y1:y2, x1:x2]

        if plate.size == 0:
            continue

        # Prefer highest confidence detection
        if confidence > best_conf:

            best_conf = confidence
            best_plate = plate.copy()

    # ------------------------------------------------
    # OCR best plate
    # ------------------------------------------------

    if best_plate is not None:

        readings = run_ocr(best_plate)

        for reading in readings:

            vehicle_results[vehicle_id].append(
                reading
            )

        # Save plate crop
        crop_name = (
            f"ID_{vehicle_id}_"
            f"{os.path.splitext(filename)[0]}"
            "_PLATE.jpg"
        )

        cv2.imwrite(
            os.path.join(
                OUTPUT_DIR,
                crop_name
            ),
            best_plate
        )

    # ------------------------------------------------
    # Progress
    # ------------------------------------------------

    if i % 25 == 0:

        print(
            f"Processed {i}/{len(files)} | "
            f"Vehicles with plates: "
            f"{len(vehicle_results)}"
        )


# ==================================================
# SELECT BEST PLATE FOR EACH VEHICLE
# ==================================================

final_results = []

for vehicle_id in sorted(vehicle_results):

    readings = vehicle_results[vehicle_id]

    if not readings:

        final_plate = ""

    else:

        # Count repeated OCR readings
        counts = Counter(readings)

        # Most common reading
        final_plate, occurrences = (
            counts.most_common(1)[0]
        )

    final_results.append(
        [
            vehicle_id,
            final_plate,
            len(vehicle_results[vehicle_id])
        ]
    )


# ==================================================
# SAVE CSV
# ==================================================

with open(
    CSV_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "Vehicle_ID",
            "Plate_Number",
            "OCR_Readings"
        ]
    )

    writer.writerows(final_results)


# ==================================================
# DISPLAY RESULTS
# ==================================================

print()
print("==========================================")
print("VEHICLE PLATE OCR COMPLETE")
print("==========================================")

print(
    "Vehicles with detected plates:",
    len(final_results)
)

print(
    "Results:",
    CSV_FILE
)

print()

for vehicle_id, plate, count in final_results:

    print(
        f"ID {vehicle_id}: "
        f"{plate} "
        f"({count} OCR readings)"
    )

print()
print("==========================================")