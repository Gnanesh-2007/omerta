import os
import csv
from collections import defaultdict

# ============================================================
# AICITY 2022 - GROUND TRUTH MULTI-CAMERA VEHICLE ANALYSIS
# ============================================================

DATASET = os.path.join(
    os.environ["USERPROFILE"],
    "Downloads",
    "AICity22_Track1_MTMC_Tracking"
)

TRAIN_DIR = os.path.join(DATASET, "train")
OUTPUT_DIR = "multicamera_gt_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Find all GT files
# ------------------------------------------------------------

print("=" * 70)
print("AICITY 2022 MULTI-CAMERA GROUND TRUTH ANALYSIS")
print("=" * 70)

print()
print("Dataset:")
print(DATASET)
print()

if not os.path.exists(TRAIN_DIR):
    print("ERROR: train folder not found!")
    print(TRAIN_DIR)
    input("Press Enter to exit...")
    raise SystemExit


# ------------------------------------------------------------
# Structure:
#
# train/
#   S01/
#      c001/
#          gt/
#              gt.txt
# ------------------------------------------------------------

gt_files = []

for scenario in sorted(os.listdir(TRAIN_DIR)):

    scenario_path = os.path.join(TRAIN_DIR, scenario)

    if not os.path.isdir(scenario_path):
        continue

    for camera in sorted(os.listdir(scenario_path)):

        camera_path = os.path.join(scenario_path, camera)

        if not os.path.isdir(camera_path):
            continue

        gt_path = os.path.join(
            camera_path,
            "gt",
            "gt.txt"
        )

        if os.path.exists(gt_path):

            gt_files.append({
                "scenario": scenario,
                "camera": camera,
                "path": gt_path
            })


print("GT files found:", len(gt_files))
print()


# ------------------------------------------------------------
# Read GT
# ------------------------------------------------------------

# vehicle_tracks:
#
# vehicle_tracks[vehicle_id][camera] =
# {
#     first_frame,
#     last_frame,
#     frames,
#     boxes
# }
#
# ------------------------------------------------------------

vehicle_tracks = defaultdict(
    lambda: defaultdict(
        lambda: {
            "first_frame": None,
            "last_frame": None,
            "frames": [],
            "boxes": []
        }
    )
)


total_lines = 0
valid_lines = 0


for item in gt_files:

    scenario = item["scenario"]
    camera = item["camera"]
    gt_path = item["path"]

    print(
        f"Reading {scenario}/{camera}/gt/gt.txt"
    )

    try:

        with open(
            gt_path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                total_lines += 1

                parts = line.split(",")

                if len(parts) < 6:
                    continue

                try:

                    frame_id = int(float(parts[0]))
                    vehicle_id = int(float(parts[1]))

                    x = float(parts[2])
                    y = float(parts[3])
                    w = float(parts[4])
                    h = float(parts[5])

                except ValueError:
                    continue

                valid_lines += 1

                track = vehicle_tracks[
                    vehicle_id
                ][
                    f"{scenario}/{camera}"
                ]

                if track["first_frame"] is None:
                    track["first_frame"] = frame_id

                track["last_frame"] = frame_id

                track["frames"].append(frame_id)

                track["boxes"].append(
                    (
                        x,
                        y,
                        w,
                        h
                    )
                )

    except Exception as e:

        print(
            "ERROR reading:",
            gt_path,
            e
        )


# ------------------------------------------------------------
# Find vehicles appearing in multiple cameras
# ------------------------------------------------------------

multi_camera_vehicles = {}

for vehicle_id, cameras in vehicle_tracks.items():

    if len(cameras) >= 2:

        multi_camera_vehicles[vehicle_id] = cameras


print()
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print()
print("GT lines:", total_lines)
print("Valid lines:", valid_lines)

print(
    "Unique vehicle IDs:",
    len(vehicle_tracks)
)

print(
    "Vehicles appearing in >= 2 cameras:",
    len(multi_camera_vehicles)
)

print()


# ------------------------------------------------------------
# CSV 1
# Vehicle -> Cameras
# ------------------------------------------------------------

camera_csv = os.path.join(
    OUTPUT_DIR,
    "multicamera_vehicle_summary.csv"
)

with open(
    camera_csv,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Vehicle_ID",
        "Number_of_Cameras",
        "Cameras"
    ])

    for vehicle_id in sorted(
        multi_camera_vehicles
    ):

        cameras = sorted(
            multi_camera_vehicles[
                vehicle_id
            ].keys()
        )

        writer.writerow([
            vehicle_id,
            len(cameras),
            " | ".join(cameras)
        ])


# ------------------------------------------------------------
# CSV 2
# Detailed tracks
# ------------------------------------------------------------

track_csv = os.path.join(
    OUTPUT_DIR,
    "multicamera_vehicle_tracks.csv"
)

with open(
    track_csv,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Vehicle_ID",
        "Scenario",
        "Camera",
        "First_Frame",
        "Last_Frame",
        "Number_of_Frames",
        "X",
        "Y",
        "Width",
        "Height"
    ])

    for vehicle_id in sorted(
        multi_camera_vehicles
    ):

        cameras = multi_camera_vehicles[
            vehicle_id
        ]

        for camera_key in sorted(cameras):

            scenario, camera = camera_key.split(
                "/"
            )

            data = cameras[camera_key]

            # representative frame
            middle = len(data["frames"]) // 2

            frame = data["frames"][middle]

            box = data["boxes"][middle]

            writer.writerow([
                vehicle_id,
                scenario,
                camera,
                data["first_frame"],
                data["last_frame"],
                len(data["frames"]),
                box[0],
                box[1],
                box[2],
                box[3]
            ])


# ------------------------------------------------------------
# Print examples
# ------------------------------------------------------------

print("=" * 70)
print("SAMPLE MULTI-CAMERA VEHICLES")
print("=" * 70)

count = 0

for vehicle_id in sorted(
    multi_camera_vehicles
):

    cameras = sorted(
        multi_camera_vehicles[
            vehicle_id
        ].keys()
    )

    print(
        f"Vehicle {vehicle_id}: "
        f"{' -> '.join(cameras)}"
    )

    count += 1

    if count >= 30:
        break


print()
print("=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print()
print(camera_csv)
print(track_csv)

print()
print("NEXT STEP:")
print(
    "We will use these IDs to extract "
    "clear vehicle images from the videos."
)

print()