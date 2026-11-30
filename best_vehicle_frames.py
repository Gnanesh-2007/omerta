import cv2
import csv
import os
from collections import defaultdict

VIDEO = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\vdo.avi"

TRACK_FILE = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\mtsc\mtsc_deepsort_yolo3.txt"

OUTPUT_DIR = "best_vehicle_frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD TRACKING DATA
# --------------------------------------------------

tracks = defaultdict(list)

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

            tracks[frame_id].append(
                (vehicle_id, x, y, w, h)
            )

        except ValueError:
            continue

print("Tracking data loaded")
print("Frames:", len(tracks))

# --------------------------------------------------
# FIND LARGEST CROP FOR EACH VEHICLE
# --------------------------------------------------

best = {}

for frame_id, detections in tracks.items():

    for vehicle_id, x, y, w, h in detections:

        area = w * h

        if vehicle_id not in best or area > best[vehicle_id][0]:

            best[vehicle_id] = (
                area,
                frame_id,
                x,
                y,
                w,
                h
            )

print("Vehicles found:", len(best))

# --------------------------------------------------
# OPEN VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

# --------------------------------------------------
# EXTRACT BEST FRAME FOR EACH VEHICLE
# --------------------------------------------------

for vehicle_id, data in best.items():

    area, frame_id, x, y, w, h = data

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1)

    ret, frame = cap.read()

    if not ret:
        continue

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(frame.shape[1], int(x + w))
    y2 = min(frame.shape[0], int(y + h))

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        continue

    filename = os.path.join(
        OUTPUT_DIR,
        f"ID_{vehicle_id}_frame_{frame_id:06d}_area_{int(area)}.jpg"
    )

    cv2.imwrite(filename, crop)

    print(
        f"ID {vehicle_id}: "
        f"frame {frame_id}, "
        f"size {x2-x1}x{y2-y1}"
    )

cap.release()

print()
print("==============================")
print("BEST VEHICLE FRAMES CREATED")
print("Folder:", OUTPUT_DIR)
print("==============================")