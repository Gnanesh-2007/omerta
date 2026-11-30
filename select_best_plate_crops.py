import os
import cv2
import re
import shutil
import numpy as np
from collections import defaultdict

# ============================================================
# OMERTA - SELECT BEST PLATE CROPS
# Quality-Aware & Resolution-Prioritizing Selection
# ============================================================

INPUT_DIR = os.path.join(
    os.getcwd(),
    "multicamera_plate_detections"
)

OUTPUT_DIR = os.path.join(
    os.getcwd(),
    "best_plate_crops"
)

# Number of top crops to keep per vehicle per camera
TOP_PER_CAMERA = 3

# Minimum dimensions required for reliable OCR
MIN_WIDTH = 24
MIN_HEIGHT = 12
MIN_AREA = 350


# ============================================================
# ADVANCED IMAGE QUALITY SCORING
# ============================================================

def compute_quality_score(image):
    """
    Computes a comprehensive quality score based on:
    1. Absolute resolution (w * h)
    2. Edge sharpness (Laplacian variance)
    3. Contrast & dynamic range (standard deviation)
    4. Aspect ratio (penalizes non-plate shapes)
    5. Brightness uniformity
    """
    if image is None or image.size == 0:
        return 0.0, {}

    h, w = image.shape[:2]

    # Enforce strict minimum resolution
    if w < MIN_WIDTH or h < MIN_HEIGHT or (w * h) < MIN_AREA:
        return 0.0, {"reject_reason": f"Too small ({w}x{h})"}

    # 1. Size score
    area = w * h
    size_score = min(np.sqrt(area) / 1.5, 100.0)

    # 2. Sharpness (Laplacian variance)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = min(laplacian_var / 15.0, 100.0)

    # 3. Contrast (Intensity standard deviation)
    contrast = float(gray.std())
    contrast_score = min(contrast * 2.2, 100.0)

    # 4. Aspect Ratio (Typical plate is 2.0 to 5.5)
    aspect_ratio = w / float(h)
    if 2.0 <= aspect_ratio <= 5.5:
        ratio_score = 100.0
    elif 1.5 <= aspect_ratio < 2.0 or 5.5 < aspect_ratio <= 7.0:
        ratio_score = 65.0
    elif 1.2 <= aspect_ratio < 1.5 or 7.0 < aspect_ratio <= 9.0:
        ratio_score = 30.0
    else:
        ratio_score = 10.0

    # 5. Dynamic range
    mean_val = float(gray.mean())
    if 30 <= mean_val <= 225:
        brightness_score = 100.0
    else:
        brightness_score = max(0.0, 100.0 - abs(mean_val - 128.0) * 1.2)

    total_score = (
        size_score * 0.35 +
        sharpness_score * 0.30 +
        contrast_score * 0.15 +
        ratio_score * 0.10 +
        brightness_score * 0.10
    )

    metrics = {
        "width": w,
        "height": h,
        "area": area,
        "sharpness": round(laplacian_var, 2),
        "contrast": round(contrast, 2),
        "aspect_ratio": round(aspect_ratio, 2),
        "total_score": round(total_score, 2)
    }

    return total_score, metrics


# ============================================================
# PARSE FILENAME METADATA
# ============================================================

def parse_filename(filename):
    match = re.search(
        r"vehicle_(\d+)_S(\d+)_c(\d+)_frame_(\d+)_plate_(\d+)",
        filename,
        re.IGNORECASE
    )

    if not match:
        alt_match = re.search(
            r"ID_(\d+)_.*?(S\d+)_?(c\d+).*?frame_(\d+)",
            filename,
            re.IGNORECASE
        )
        if alt_match:
            return (
                int(alt_match.group(1)),
                alt_match.group(2).upper(),
                alt_match.group(3).lower(),
                int(alt_match.group(4)),
                1
            )
        return None

    vehicle_id = int(match.group(1))
    scenario = "S" + match.group(2)
    camera = "c" + match.group(3)
    frame = int(match.group(4))
    plate_idx = int(match.group(5))

    return (vehicle_id, scenario, camera, frame, plate_idx)


# ============================================================
# MAIN SELECTION PROCESS
# ============================================================

def select_best_crops(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR, top_k=TOP_PER_CAMERA):
    print("=" * 70)
    print("OMERTA - BEST PLATE CROP SELECTION")
    print("=" * 70)
    print(f"Input Directory:  {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Top Crops / Cam:  {top_k}")
    print(f"Min Dimensions:   {MIN_WIDTH}x{MIN_HEIGHT} px (Min Area: {MIN_AREA} px)")
    print()

    if not os.path.exists(input_dir):
        print(f"ERROR: Input directory does not exist: {input_dir}")
        return 0

    # Clean previous crops to avoid stale artifacts
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("Scanning plate detection candidates...")
    candidates = []

    for root, _, files in os.walk(input_dir):
        for filename in files:
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            parsed = parse_filename(filename)
            if parsed is None:
                continue

            full_path = os.path.join(root, filename)
            candidates.append((full_path, filename, parsed))

    print(f"Total plate detection files found: {len(candidates)}")

    groups = defaultdict(list)
    for full_path, filename, parsed in candidates:
        v_id, scen, cam, frame, p_num = parsed
        key = (v_id, scen, cam)
        groups[key].append((full_path, filename, frame, p_num))

    print(f"Vehicle-Camera Groups identified:  {len(groups)}")
    print("-" * 70)

    selected_count = 0
    rejected_count = 0
    all_sizes = []

    for key, group_items in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        v_id, scen, cam = key
        scored_items = []

        for full_path, filename, frame, p_num in group_items:
            img = cv2.imread(full_path)
            if img is None:
                rejected_count += 1
                continue

            score, metrics = compute_quality_score(img)
            if score <= 0.0:
                rejected_count += 1
                continue

            all_sizes.append((metrics["width"], metrics["height"]))
            scored_items.append((score, full_path, filename, frame, p_num, metrics))

        if not scored_items:
            continue

        scored_items.sort(key=lambda x: x[0], reverse=True)
        top_selected = scored_items[:top_k]

        dest_dir = os.path.join(output_dir, f"vehicle_{v_id}", f"{scen}_{cam}")
        os.makedirs(dest_dir, exist_ok=True)

        for rank, (score, full_path, filename, frame, p_num, metrics) in enumerate(top_selected, 1):
            clean_name = f"rank_{rank}_score_{score:.1f}_{filename}"
            dest_path = os.path.join(dest_dir, clean_name)
            shutil.copy2(full_path, dest_path)
            selected_count += 1

    print("=" * 70)
    print("SELECTION SUMMARY")
    print("=" * 70)
    print(f"Total Candidates Scanned: {len(candidates)}")
    print(f"Selected High-Res Crops:  {selected_count}")
    print(f"Rejected Low-Quality:     {rejected_count}")
    if all_sizes:
        avg_w = sum(x[0] for x in all_sizes) / len(all_sizes)
        avg_h = sum(x[1] for x in all_sizes) / len(all_sizes)
        print(f"Average Selected Dimensions: {avg_w:.1f} x {avg_h:.1f} pixels")
    print(f"Results saved to: {output_dir}")
    print("=" * 70)
    return selected_count


if __name__ == "__main__":
    select_best_crops()