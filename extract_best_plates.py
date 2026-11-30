import cv2
import csv
import os

# --------------------------------------------------
# PATHS
# --------------------------------------------------

VIDEO = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\vdo.avi"

TRACK_FILE = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\mtsc\mtsc_deepsort_yolo3.txt"

OUTPUT_DIR = "best_plate_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# VEHICLES / FRAMES WE FOUND
# --------------------------------------------------

TARGETS = {
    168: 772,
    270: 1525,
    274: 1559,
    282: 1596,
    292: 1658
}

# --------------------------------------------------
# LOAD TRACKING DATA
# --------------------------------------------------

tracks = {}

with open(TRACK_FILE, "r") as f:

    reader = csv.reader(f)

    for row in reader:

        if len(row) < 6:
            continue

        try:
            frame_id = int(row[0])
            vehicle_id = int(row[1])

            x = float(row[2])
            y = float(row[3])
            w = float(row[4])
            h = float(row[5])

            if vehicle_id in TARGETS:
                if frame_id == TARGETS[vehicle_id]:
                    tracks[vehicle_id] = (
                        frame_id,
                        x,
                        y,
                        w,
                        h
                    )

        except ValueError:
            continue

print("Target vehicles found:", len(tracks))

# --------------------------------------------------
# OPEN ORIGINAL VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open original video")

fps = cap.get(cv2.CAP_PROP_FPS)

print("FPS:", fps)

# --------------------------------------------------
# EXTRACT ORIGINAL-RESOLUTION VEHICLE CROPS
# --------------------------------------------------

for vehicle_id, data in tracks.items():

    frame_id, x, y, w, h = data

    print(
        f"Extracting ID {vehicle_id} "
        f"from frame {frame_id}"
    )

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_id - 1
    )

    ret, frame = cap.read()

    if not ret:
        print(
            f"Could not read frame {frame_id}"
        )
        continue

    # --------------------------------------------------
    # VEHICLE BOUNDING BOX
    # --------------------------------------------------

    x1 = int(x)
    y1 = int(y)
    x2 = int(x + w)
    y2 = int(y + h)

    # Add padding around vehicle
    padding_x = int(w * 0.20)
    padding_y = int(h * 0.20)

    x1 = max(0, x1 - padding_x)
    y1 = max(0, y1 - padding_y)

    x2 = min(
        frame.shape[1],
        x2 + padding_x
    )

    y2 = min(
        frame.shape[0],
        y2 + padding_y
    )

    vehicle = frame[y1:y2, x1:x2]

    if vehicle.size == 0:
        continue

    # --------------------------------------------------
    # SAVE ORIGINAL VEHICLE CROP
    # --------------------------------------------------

    filename = (
        f"ID_{vehicle_id}"
        f"_frame_{frame_id:06d}"
        f"_ORIGINAL.jpg"
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    cv2.imwrite(
        output_path,
        vehicle
    )

    print("Saved:", output_path)

# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

cap.release()

print()
print("==============================")
print("EXTRACTION COMPLETE")
print("Output folder:", OUTPUT_DIR)
print("==============================")