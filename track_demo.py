import cv2
import csv
import os
from collections import defaultdict, deque

# --------------------------------------------------
# PATHS
# --------------------------------------------------

VIDEO = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\vdo.avi"

TRACK_FILE = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\mtsc\mtsc_deepsort_yolo3.txt"

OUTPUT = "tracking_demo.mp4"

# Folder where vehicle crops will be saved
CROP_DIR = "vehicle_crops"

# Save one crop every N frames
CROP_INTERVAL = 5

# --------------------------------------------------
# CREATE CROP DIRECTORY
# --------------------------------------------------

os.makedirs(CROP_DIR, exist_ok=True)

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
print("Frames with tracking data:", len(tracks))

# --------------------------------------------------
# OPEN VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise RuntimeError("Could not open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("FPS:", fps)
print("Resolution:", width, "x", height)

# --------------------------------------------------
# OUTPUT VIDEO
# --------------------------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT,
    fourcc,
    fps,
    (width, height)
)

# --------------------------------------------------
# TRAJECTORY HISTORY
# --------------------------------------------------

trajectories = defaultdict(lambda: deque(maxlen=40))

# --------------------------------------------------
# CROP COUNTER
# --------------------------------------------------

crop_count = 0

# --------------------------------------------------
# PROCESS VIDEO
# --------------------------------------------------

frame_number = 1

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Tracking objects for this frame
    current_tracks = tracks.get(frame_number, [])

    active_ids = set()

    for vehicle_id, x, y, w, h in current_tracks:

        # ------------------------------------------
        # BOUNDING BOX
        # ------------------------------------------

        x1 = int(x)
        y1 = int(y)
        x2 = int(x + w)
        y2 = int(y + h)

        # Keep coordinates inside image
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))

        # ------------------------------------------
        # CENTER POINT
        # ------------------------------------------

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        active_ids.add(vehicle_id)

        # ------------------------------------------
        # SAVE TRAJECTORY
        # ------------------------------------------

        trajectories[vehicle_id].append((cx, cy))

        # ------------------------------------------
        # SAVE VEHICLE CROP
        # ------------------------------------------

        if (
            frame_number % CROP_INTERVAL == 0
            and x2 > x1
            and y2 > y1
        ):

            crop = frame[y1:y2, x1:x2]

            # Ignore extremely tiny detections
            crop_h, crop_w = crop.shape[:2]

            if crop_w >= 40 and crop_h >= 40:

                # One folder per vehicle ID
                vehicle_folder = os.path.join(
                    CROP_DIR,
                    f"ID_{vehicle_id}"
                )

                os.makedirs(
                    vehicle_folder,
                    exist_ok=True
                )

                crop_filename = os.path.join(
                    vehicle_folder,
                    f"frame_{frame_number:06d}.jpg"
                )

                cv2.imwrite(
                    crop_filename,
                    crop,
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                )

                crop_count += 1

        # ------------------------------------------
        # DRAW BOUNDING BOX
        # ------------------------------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # ------------------------------------------
        # VEHICLE ID
        # ------------------------------------------

        label = f"ID {vehicle_id}"

        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # --------------------------------------------------
    # DRAW TRAJECTORIES
    # --------------------------------------------------

    for vehicle_id in active_ids:

        points = list(trajectories[vehicle_id])

        for i in range(1, len(points)):

            cv2.line(
                frame,
                points[i - 1],
                points[i],
                (255, 0, 0),
                3
            )

    # --------------------------------------------------
    # INFORMATION PANEL
    # --------------------------------------------------

    vehicle_count = len(current_tracks)

    cv2.rectangle(
        frame,
        (20, 20),
        (390, 115),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        "CAMERA: S01-C001",
        (35, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (35, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Crops saved: {crop_count}",
        (35, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------
    # WRITE FRAME
    # --------------------------------------------------

    out.write(frame)

    frame_number += 1

    if frame_number % 100 == 0:
        print(
            "Processed frame:",
            frame_number,
            "| Crops:",
            crop_count
        )

# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

cap.release()
out.release()

print()
print("================================")
print("Tracking demo created!")
print("Output:", OUTPUT)
print("Vehicle crops:", CROP_DIR)
print("Total crops:", crop_count)
print("================================")