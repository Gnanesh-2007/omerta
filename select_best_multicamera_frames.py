import os
import cv2
import shutil

# ============================================================
# SELECT BEST FRAMES FROM MULTI-CAMERA VEHICLE CROPS
# ============================================================

INPUT_DIR = os.path.join(
    os.getcwd(),
    "multicamera_vehicle_crops"
)

OUTPUT_DIR = os.path.join(
    os.getcwd(),
    "best_multicamera_frames"
)

# Number of best frames to keep from EACH camera
TOP_FRAMES_PER_CAMERA = 10

# Ignore extremely small images
MIN_WIDTH = 80
MIN_HEIGHT = 50


# ============================================================
# SHARPNESS SCORE
# ============================================================

def sharpness_score(image):
    """
    Laplacian variance:
    higher = generally sharper image
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()


# ============================================================
# CHECK INPUT
# ============================================================

print("=" * 70)
print("BEST MULTI-CAMERA FRAME SELECTION")
print("=" * 70)

print()
print("Input:")
print(INPUT_DIR)

print()
print("Output:")
print(OUTPUT_DIR)

if not os.path.exists(INPUT_DIR):

    print()
    print("ERROR: multicamera_vehicle_crops does not exist.")
    raise SystemExit


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# FIND VEHICLE FOLDERS
# ============================================================

vehicle_folders = []

for name in os.listdir(INPUT_DIR):

    path = os.path.join(
        INPUT_DIR,
        name
    )

    if os.path.isdir(path):

        vehicle_folders.append(
            name
        )


vehicle_folders.sort(
    key=lambda x: int(x.split("_")[-1])
    if x.split("_")[-1].isdigit()
    else 999999
)


print()
print(
    "Vehicle folders found:",
    len(vehicle_folders)
)


# ============================================================
# PROCESS EACH VEHICLE
# ============================================================

total_selected = 0


for vehicle_index, vehicle_name in enumerate(
    vehicle_folders,
    start=1
):

    vehicle_path = os.path.join(
        INPUT_DIR,
        vehicle_name
    )

    output_vehicle_path = os.path.join(
        OUTPUT_DIR,
        vehicle_name
    )

    os.makedirs(
        output_vehicle_path,
        exist_ok=True
    )

    print()
    print("-" * 70)
    print(
        f"[{vehicle_index}/{len(vehicle_folders)}] {vehicle_name}"
    )

    # --------------------------------------------------------
    # CAMERA FOLDERS
    # --------------------------------------------------------

    camera_folders = []

    for camera_name in os.listdir(vehicle_path):

        camera_path = os.path.join(
            vehicle_path,
            camera_name
        )

        if os.path.isdir(camera_path):

            camera_folders.append(
                camera_name
            )

    camera_folders.sort()

    print(
        "Cameras:",
        len(camera_folders)
    )

    # --------------------------------------------------------
    # PROCESS EACH CAMERA
    # --------------------------------------------------------

    for camera_name in camera_folders:

        camera_path = os.path.join(
            vehicle_path,
            camera_name
        )

        output_camera_path = os.path.join(
            output_vehicle_path,
            camera_name
        )

        os.makedirs(
            output_camera_path,
            exist_ok=True
        )

        candidates = []

        # ----------------------------------------------------
        # READ IMAGES
        # ----------------------------------------------------

        for filename in os.listdir(camera_path):

            if not filename.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            image_path = os.path.join(
                camera_path,
                filename
            )

            image = cv2.imread(
                image_path
            )

            if image is None:
                continue

            height, width = image.shape[:2]

            if width < MIN_WIDTH:
                continue

            if height < MIN_HEIGHT:
                continue

            score = sharpness_score(
                image
            )

            candidates.append(
                (
                    score,
                    filename,
                    image_path
                )
            )

        if not candidates:

            print(
                f"  {camera_name}: no usable images"
            )

            continue

        # ----------------------------------------------------
        # SORT BY SHARPNESS
        # ----------------------------------------------------

        candidates.sort(
            key=lambda x: x[0],
            reverse=True
        )

        selected = candidates[
            :TOP_FRAMES_PER_CAMERA
        ]

        # ----------------------------------------------------
        # COPY BEST FRAMES
        # ----------------------------------------------------

        for rank, (
            score,
            filename,
            source_path
        ) in enumerate(
            selected,
            start=1
        ):

            destination_name = (
                f"{rank:02d}_"
                f"score_{score:.1f}_"
                f"{filename}"
            )

            destination_path = os.path.join(
                output_camera_path,
                destination_name
            )

            shutil.copy2(
                source_path,
                destination_path
            )

        total_selected += len(selected)

        best_score = selected[0][0]

        print(
            f"  {camera_name}: "
            f"{len(candidates)} frames -> "
            f"{len(selected)} selected "
            f"(best score: {best_score:.1f})"
        )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("SELECTION COMPLETE")
print("=" * 70)

print()
print(
    "Vehicles processed:",
    len(vehicle_folders)
)

print(
    "Frames selected:",
    total_selected
)

print()
print(
    "Results saved to:"
)

print(
    OUTPUT_DIR
)

print()
print("=" * 70)