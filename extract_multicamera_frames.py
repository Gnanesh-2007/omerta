import os
import cv2
from collections import defaultdict


# ============================================================
# AICITY 2022
# EXTRACT SAME VEHICLE FROM MULTIPLE CAMERAS
# ============================================================

DATASET = os.path.join(
    os.environ["USERPROFILE"],
    "Downloads",
    "AICity22_Track1_MTMC_Tracking"
)

TRAIN_DIR = os.path.join(DATASET, "train")

OUTPUT_DIR = os.path.join(
    os.getcwd(),
    "multicamera_vehicle_crops"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

# Number of frames to extract from each vehicle/camera
FRAMES_PER_CAMERA = 5

# Minimum vehicle crop size
MIN_WIDTH = 40
MIN_HEIGHT = 40

# Extra pixels around vehicle bounding box
PADDING = 10


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("AICITY MULTI-CAMERA VEHICLE FRAME EXTRACTION")
print("=" * 70)

print()
print("Dataset:")
print(DATASET)
print()

print("Train directory:")
print(TRAIN_DIR)
print()


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(TRAIN_DIR):

    print("ERROR: train folder does not exist!")
    print(TRAIN_DIR)

    raise SystemExit


# ============================================================
# DATA STRUCTURE
# ============================================================

# vehicle_tracks[vehicle_id][camera_key][frame_number]
#
# Example:
#
# vehicle_tracks[168]["S01/c001"][123]
#     = (x, y, w, h)

vehicle_tracks = defaultdict(
    lambda: defaultdict(dict)
)


# ============================================================
# FIND GT FILES + VIDEOS
# ============================================================

gt_files = []


for scenario in sorted(os.listdir(TRAIN_DIR)):

    scenario_path = os.path.join(
        TRAIN_DIR,
        scenario
    )

    if not os.path.isdir(scenario_path):
        continue


    for camera in sorted(os.listdir(scenario_path)):

        camera_path = os.path.join(
            scenario_path,
            camera
        )

        if not os.path.isdir(camera_path):
            continue


        gt_path = os.path.join(
            camera_path,
            "gt",
            "gt.txt"
        )

        video_path = os.path.join(
            camera_path,
            "vdo.avi"
        )


        if (
            os.path.exists(gt_path)
            and
            os.path.exists(video_path)
        ):

            gt_files.append(
                (
                    scenario,
                    camera,
                    gt_path,
                    video_path
                )
            )


print(
    "Camera GT + video pairs found:",
    len(gt_files)
)

print()


# ============================================================
# LOAD GROUND TRUTH
# ============================================================

for scenario, camera, gt_path, video_path in gt_files:

    camera_key = f"{scenario}/{camera}"

    print(
        f"Reading {camera_key}"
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


                parts = line.split(",")


                # Need at least:
                #
                # frame
                # id
                # x
                # y
                # width
                # height

                if len(parts) < 6:
                    continue


                try:

                    frame_number = int(
                        float(parts[0])
                    )

                    vehicle_id = int(
                        float(parts[1])
                    )

                    x = float(parts[2])
                    y = float(parts[3])
                    w = float(parts[4])
                    h = float(parts[5])


                except ValueError:

                    continue


                # Ignore invalid bounding boxes

                if w <= 0 or h <= 0:
                    continue


                # Ignore very small vehicles

                if (
                    w < MIN_WIDTH
                    or
                    h < MIN_HEIGHT
                ):

                    continue


                vehicle_tracks[
                    vehicle_id
                ][
                    camera_key
                ][
                    frame_number
                ] = (
                    x,
                    y,
                    w,
                    h
                )


    except (OSError, IOError) as e:

        print(
            f"Could not read {camera_key}: {e}"
        )


# ============================================================
# FIND VEHICLES IN MULTIPLE CAMERAS
# ============================================================

print()
print("=" * 70)
print("FINDING MULTI-CAMERA VEHICLES")
print("=" * 70)
print()


multi_camera = {}


for vehicle_id, cameras in vehicle_tracks.items():

    if len(cameras) >= 2:

        multi_camera[vehicle_id] = cameras


print(
    "Vehicles appearing in multiple cameras:",
    len(multi_camera)
)

print()


# ============================================================
# PRINT MULTI-CAMERA VEHICLES
# ============================================================

if len(multi_camera) == 0:

    print(
        "WARNING: No vehicles were found in multiple cameras."
    )

    print()
    print(
        "This may mean the GT IDs are not shared across cameras"
    )

    print(
        "or the current dataset split does not contain usable"
    )

    print(
        "cross-camera identities."
    )

    raise SystemExit


for vehicle_id, cameras in sorted(
    multi_camera.items()
):

    print(
        f"Vehicle ID {vehicle_id}:"
    )

    for camera_key, frames in sorted(
        cameras.items()
    ):

        print(
            f"    {camera_key}: {len(frames)} frames"
        )

    print()


# ============================================================
# EXTRACT FRAMES
# ============================================================

print()
print("=" * 70)
print("EXTRACTING VEHICLE FRAMES")
print("=" * 70)
print()


total_extracted = 0


for vehicle_id, cameras in sorted(
    multi_camera.items()
):


    vehicle_output_dir = os.path.join(
        OUTPUT_DIR,
        f"vehicle_{vehicle_id}"
    )

    os.makedirs(
        vehicle_output_dir,
        exist_ok=True
    )


    for camera_key, frames in sorted(
        cameras.items()
    ):


        # camera_key example:
        #
        # S01/c001

        scenario, camera = camera_key.split(
            "/"
        )


        video_path = os.path.join(
            TRAIN_DIR,
            scenario,
            camera,
            "vdo.avi"
        )


        if not os.path.exists(video_path):

            print(
                f"Video missing: {video_path}"
            )

            continue


        # ----------------------------------------------------
        # Select frames
        # ----------------------------------------------------

        frame_numbers = sorted(
            frames.keys()
        )


        if len(frame_numbers) > FRAMES_PER_CAMERA:

            # Select evenly spaced frames

            step = (
                len(frame_numbers)
                /
                FRAMES_PER_CAMERA
            )

            selected_frames = []

            for i in range(
                FRAMES_PER_CAMERA
            ):

                index = int(
                    i * step
                )

                if index >= len(frame_numbers):
                    index = len(frame_numbers) - 1

                selected_frames.append(
                    frame_numbers[index]
                )

        else:

            selected_frames = frame_numbers


        # Remove duplicates while preserving order

        selected_frames = list(
            dict.fromkeys(
                selected_frames
            )
        )


        # ----------------------------------------------------
        # Open video
        # ----------------------------------------------------

        cap = cv2.VideoCapture(
            video_path
        )


        if not cap.isOpened():

            print(
                f"Could not open video: {video_path}"
            )

            continue


        camera_output_dir = os.path.join(
            vehicle_output_dir,
            camera_key.replace("/", "_")
        )

        os.makedirs(
            camera_output_dir,
            exist_ok=True
        )


        # ----------------------------------------------------
        # Extract selected frames
        # ----------------------------------------------------

        for frame_number in selected_frames:


            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number - 1
            )


            success, frame = cap.read()


            if not success:

                print(
                    f"Could not read frame "
                    f"{frame_number} "
                    f"from {camera_key}"
                )

                continue


            # Get image dimensions

            frame_height, frame_width = frame.shape[:2]


            # Get bounding box

            x, y, w, h = frames[
                frame_number
            ]


            # ------------------------------------------------
            # Add padding
            # ------------------------------------------------

            x1 = max(
                0,
                int(x - PADDING)
            )

            y1 = max(
                0,
                int(y - PADDING)
            )

            x2 = min(
                frame_width,
                int(x + w + PADDING)
            )

            y2 = min(
                frame_height,
                int(y + h + PADDING)
            )


            # ------------------------------------------------
            # Crop vehicle
            # ------------------------------------------------

            crop = frame[
                y1:y2,
                x1:x2
            ]


            if crop.size == 0:

                continue


            crop_height, crop_width = crop.shape[:2]


            if (
                crop_width < MIN_WIDTH
                or
                crop_height < MIN_HEIGHT
            ):

                continue


            # ------------------------------------------------
            # Save crop
            # ------------------------------------------------

            output_filename = (
                f"vehicle_{vehicle_id}_"
                f"{camera_key.replace('/', '_')}_"
                f"frame_{frame_number:06d}.jpg"
            )


            output_path = os.path.join(
                camera_output_dir,
                output_filename
            )


            cv2.imwrite(
                output_path,
                crop
            )


            total_extracted += 1


        cap.release()


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("EXTRACTION COMPLETE")
print("=" * 70)

print()
print(
    "Multi-camera vehicles:",
    len(multi_camera)
)

print(
    "Vehicle crops extracted:",
    total_extracted
)

print()
print(
    "Output folder:"
)

print(
    OUTPUT_DIR
)

print()
print("=" * 70)