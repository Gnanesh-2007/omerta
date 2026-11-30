from ultralytics import YOLO
import cv2
import os

# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_DIR = "best_vehicle_frames"
OUTPUT_DIR = "plate_detections"

MODEL = "license_plate.pt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = YOLO(MODEL)

files = [
    f for f in os.listdir(INPUT_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Vehicle images:", len(files))

plates_found = 0

# --------------------------------------------------
# PROCESS VEHICLE IMAGES
# --------------------------------------------------

for i, filename in enumerate(files, 1):

    path = os.path.join(INPUT_DIR, filename)

    image = cv2.imread(path)

    if image is None:
        continue

    # --------------------------------------------------
    # PLATE DETECTION
    # --------------------------------------------------

    results = model.predict(
        source=image,
        conf=0.50,
        imgsz=1280,
        verbose=False
    )

    result = results[0]

    output = image.copy()

    found_this_image = False

    # --------------------------------------------------
    # PROCESS DETECTIONS
    # --------------------------------------------------

    for box in result.boxes:

        x1, y1, x2, y2 = (
            box.xyxy[0]
            .cpu()
            .numpy()
            .astype(int)
        )

        confidence = float(box.conf[0])

        # --------------------------------------------------
        # BASIC SIZE CHECK
        # --------------------------------------------------

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width <= 0 or box_height <= 0:
            continue

        # --------------------------------------------------
        # ASPECT RATIO CHECK
        # License plates are normally wider than tall
        # --------------------------------------------------

        aspect_ratio = box_width / box_height

        if aspect_ratio < 1.5:
            continue

        # --------------------------------------------------
        # CLAMP COORDINATES
        # --------------------------------------------------

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        # --------------------------------------------------
        # CROP PLATE
        # --------------------------------------------------

        plate = image[y1:y2, x1:x2]

        if plate.size == 0:
            continue

        # --------------------------------------------------
        # REGISTER DETECTION
        # --------------------------------------------------

        found_this_image = True
        plates_found += 1

        # --------------------------------------------------
        # DRAW DETECTION
        # --------------------------------------------------

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            f"PLATE {confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # --------------------------------------------------
        # SAVE PLATE CROP
        # --------------------------------------------------

        plate_name = (
            os.path.splitext(filename)[0]
            + "_PLATE.jpg"
        )

        cv2.imwrite(
            os.path.join(OUTPUT_DIR, plate_name),
            plate
        )

    # --------------------------------------------------
    # SAVE IMAGE WITH DETECTION
    # --------------------------------------------------

    if found_this_image:

        result_name = (
            os.path.splitext(filename)[0]
            + "_DETECTED.jpg"
        )

        cv2.imwrite(
            os.path.join(OUTPUT_DIR, result_name),
            output
        )

    # --------------------------------------------------
    # PROGRESS
    # --------------------------------------------------

    if i % 25 == 0:

        print(
            f"Processed {i}/{len(files)} | "
            f"plates found: {plates_found}"
        )

# --------------------------------------------------
# COMPLETE
# --------------------------------------------------

print()
print("==============================")
print("PLATE DETECTION COMPLETE")
print("Plates found:", plates_found)
print("Output folder:", OUTPUT_DIR)
print("==============================")