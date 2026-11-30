import cv2
import os
import re
import csv
import sys
import time
import numpy as np
import pytesseract
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================
# OMERTA - MULTI-CAMERA VEHICLE & LICENSE PLATE RECOGNITION
# High-Speed Parallel Multi-Variant OCR Engine & Consensus
# ============================================================

BASE_DIR = os.getcwd()

INPUT_DIR = os.path.join(BASE_DIR, "best_plate_crops")
OUTPUT_DIR = os.path.join(BASE_DIR, "plate_ocr")
OUTPUT_CSV = os.path.join(BASE_DIR, "vehicle_plate_results_improved.csv")
SUMMARY_CSV = os.path.join(BASE_DIR, "vehicle_plate_summary.csv")

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Recognition Constraints
MIN_LENGTH = 3
MAX_LENGTH = 10
PSM_MODES = [7, 8]
WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
NUM_WORKERS = min(14, os.cpu_count() or 4)


# ============================================================
# STRING CLEANING & SYNTAX VALIDATION
# ============================================================

def clean_ocr_text(text):
    if not text:
        return ""
    text = text.upper().strip()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def compute_format_score(plate_text):
    if not plate_text or len(plate_text) < MIN_LENGTH or len(plate_text) > MAX_LENGTH:
        return 0.0

    if len(set(plate_text)) == 1:
        return 0.0

    length = len(plate_text)
    score = 1.0

    if 4 <= length <= 8:
        score += 0.6
    else:
        score -= 0.2

    has_alpha = bool(re.search(r"[A-Z]", plate_text))
    has_digit = bool(re.search(r"[0-9]", plate_text))

    if has_alpha and has_digit:
        score += 0.5

    return max(score, 0.1)


# ============================================================
# MULTI-VARIANT IMAGE PREPROCESSING PIPELINE
# ============================================================

def generate_preprocessing_variants(image):
    variants = []
    if image is None or image.size == 0:
        return variants

    h, w = image.shape[:2]

    # 1. Bicubic Upscaling (target width at least 160px)
    scale = max(3.0, 160.0 / max(w, 1))
    upscaled = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 2. Add White Border Padding (Essential for Tesseract segmentation)
    padded = cv2.copyMakeBorder(upscaled, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=[255, 255, 255])

    # 3. Grayscale
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY) if len(padded.shape) == 3 else padded

    # 4. CLAHE + Sharpen
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray)
    gaussian_blur = cv2.GaussianBlur(clahe_img, (0, 0), 2.0)
    sharpened = cv2.addWeighted(clahe_img, 1.8, gaussian_blur, -0.8, 0)
    variants.append(("sharpened", sharpened))

    # 5. Otsu Inverted
    _, otsu_inv = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants.append(("otsu_inv", otsu_inv))

    # 6. Adaptive Gaussian Thresholding Inverted
    adaptive_inv = cv2.adaptiveThreshold(
        sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 7
    )
    variants.append(("adaptive_inv", adaptive_inv))

    return variants


# ============================================================
# OCR INFERENCE FOR A SINGLE IMAGE
# ============================================================

def process_single_plate_image(img_path):
    filename = os.path.basename(img_path)
    vehicle_id = extract_vehicle_id(img_path)
    camera = extract_camera(img_path)

    image = cv2.imread(img_path)
    if image is None:
        return {
            "Vehicle_ID": vehicle_id,
            "Camera": camera,
            "Image": filename,
            "Plate_Number": "",
            "OCR_Score": 0.0,
            "Filter_Votes": 0,
            "Dimensions": "0x0",
            "Source_Path": img_path,
            "Candidates": []
        }

    h, w = image.shape[:2]
    variants = generate_preprocessing_variants(image)
    candidates = []

    for var_name, var_img in variants:
        for psm in PSM_MODES:
            config = f"--psm {psm} -c tessedit_char_whitelist={WHITELIST}"
            try:
                raw_text = pytesseract.image_to_string(var_img, config=config)
                cleaned = clean_ocr_text(raw_text)

                if cleaned and MIN_LENGTH <= len(cleaned) <= MAX_LENGTH:
                    fmt_score = compute_format_score(cleaned)
                    if fmt_score > 0.0:
                        candidates.append({
                            "text": cleaned,
                            "format_score": fmt_score,
                            "variant": var_name,
                            "psm": psm
                        })
            except Exception:
                continue

    best_text = ""
    best_score = 0.0
    best_votes = 0

    if candidates:
        scores = defaultdict(float)
        vote_counts = defaultdict(int)

        for c in candidates:
            text = c["text"]
            scores[text] += c["format_score"]
            vote_counts[text] += 1

        best_text = max(scores.keys(), key=lambda t: (scores[t], vote_counts[t]))
        best_score = round(scores[best_text], 3)
        best_votes = vote_counts[best_text]

    return {
        "Vehicle_ID": vehicle_id,
        "Camera": camera,
        "Image": filename,
        "Plate_Number": best_text,
        "OCR_Score": best_score,
        "Filter_Votes": best_votes,
        "Dimensions": f"{w}x{h}",
        "Source_Path": img_path,
        "Candidates": [c["text"] for c in candidates]
    }


# ============================================================
# METADATA EXTRACTION HELPERS
# ============================================================

def extract_vehicle_id(path):
    match = re.search(r"vehicle_(\d+)", path, re.IGNORECASE)
    return match.group(1) if match else "UNKNOWN"


def extract_camera(path):
    match = re.search(r"(S\d+_c\d+)", path, re.IGNORECASE)
    return match.group(1).upper() if match else "UNKNOWN"


# ============================================================
# MAIN OCR & VEHICLE-LEVEL AGGREGATION PIPELINE
# ============================================================

def execute_ocr_pipeline():
    print("=" * 70, flush=True)
    print("OMERTA - HIGH-SPEED MULTI-CAMERA ALPR & VEHICLE VOTING", flush=True)
    print("=" * 70, flush=True)
    print(f"Input Directory:  {INPUT_DIR}", flush=True)
    print(f"Output Directory: {OUTPUT_DIR}", flush=True)
    print(f"Image CSV:        {OUTPUT_CSV}", flush=True)
    print(f"Summary CSV:      {SUMMARY_CSV}", flush=True)
    print(f"Parallel Workers: {NUM_WORKERS}", flush=True)
    print(flush=True)

    if not os.path.exists(INPUT_DIR):
        print(f"ERROR: Input directory not found: {INPUT_DIR}", flush=True)
        return

    if not os.path.exists(TESSERACT_PATH):
        print(f"ERROR: Tesseract binary not found at: {TESSERACT_PATH}", flush=True)
        return

    image_files = []
    for root, _, files in os.walk(INPUT_DIR):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_files.append(os.path.join(root, f))

    image_files.sort()
    total_images = len(image_files)
    print(f"Plate crops discovered: {total_images}", flush=True)
    print("=" * 70, flush=True)

    if total_images == 0:
        print("No plate crop images to process.", flush=True)
        return

    image_results = []
    vehicle_observations = defaultdict(list)
    start_time = time.time()
    completed_count = 0

    print(f"Executing parallel OCR across {NUM_WORKERS} threads...", flush=True)

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(process_single_plate_image, path): path for path in image_files}

        for future in as_completed(futures):
            res = future.result()
            completed_count += 1

            image_results.append(res)
            v_id = res["Vehicle_ID"]
            plate = res["Plate_Number"]

            if plate:
                dims_split = res["Dimensions"].split("x")
                w, h = int(dims_split[0]), int(dims_split[1]) if len(dims_split) == 2 else (50, 20)
                vehicle_observations[v_id].append({
                    "plate": plate,
                    "camera": res["Camera"],
                    "score": res["OCR_Score"],
                    "votes": res["Filter_Votes"],
                    "dims": (w, h),
                    "candidates": res["Candidates"]
                })

            if completed_count % 300 == 0 or completed_count == total_images:
                elapsed = time.time() - start_time
                fps = completed_count / max(elapsed, 0.001)
                valid_so_far = sum(1 for r in image_results if r["Plate_Number"])
                print(f"[{completed_count}/{total_images}] Processed ({fps:.1f} img/s) | Crops with OCR: {valid_so_far}", flush=True)

    image_results.sort(key=lambda r: (int(r["Vehicle_ID"]) if r["Vehicle_ID"].isdigit() else 999999, r["Camera"], r["Image"]))

    # ============================================================
    # VEHICLE-LEVEL WEIGHTED CONSENSUS VOTING
    # ============================================================
    print(flush=True)
    print("=" * 70, flush=True)
    print("COMPUTING MULTI-CAMERA VEHICLE CONSENSUS", flush=True)
    print("=" * 70, flush=True)

    vehicle_summary = []

    for v_id in sorted(vehicle_observations.keys(), key=lambda x: int(x) if x.isdigit() else 999999):
        obs_list = vehicle_observations[v_id]
        if not obs_list:
            continue

        plate_weighted_scores = defaultdict(float)
        plate_cameras = defaultdict(set)
        plate_raw_counts = defaultdict(int)
        all_readings = []

        for obs in obs_list:
            p = obs["plate"]
            cam = obs["camera"]
            w, h = obs["dims"]
            res_bonus = min(np.sqrt(w * h) / 30.0, 2.0)

            weight = obs["score"] * res_bonus
            plate_weighted_scores[p] += weight
            plate_cameras[p].add(cam)
            plate_raw_counts[p] += 1
            all_readings.append(p)

        for p in plate_weighted_scores:
            cam_count = len(plate_cameras[p])
            if cam_count > 1:
                plate_weighted_scores[p] *= (1.0 + 0.35 * (cam_count - 1))

        final_plate = max(plate_weighted_scores.keys(), key=lambda p: plate_weighted_scores[p])
        winning_score = round(plate_weighted_scores[final_plate], 2)
        total_votes = plate_raw_counts[final_plate]
        cams_agreed = len(plate_cameras[final_plate])

        vehicle_summary.append({
            "Vehicle_ID": v_id,
            "Final_Plate_Number": final_plate,
            "Votes": total_votes,
            "Weighted_Score": winning_score,
            "Distinct_Cameras": cams_agreed,
            "Total_Crops": len(obs_list),
            "All_OCR_Readings": "|".join(all_readings)
        })

    # ============================================================
    # WRITE OUTPUT CSV FILES
    # ============================================================

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Vehicle_ID", "Camera", "Image", "Plate_Number",
                "OCR_Score", "Filter_Votes", "Dimensions", "Source_Path"
            ]
        )
        writer.writeheader()
        for r in image_results:
            clean_r = {k: v for k, v in r.items() if k != "Candidates"}
            writer.writerow(clean_r)

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Vehicle_ID", "Final_Plate_Number", "Votes",
                "Weighted_Score", "Distinct_Cameras", "Total_Crops", "All_OCR_Readings"
            ]
        )
        writer.writeheader()
        writer.writerows(vehicle_summary)

    elapsed_total = time.time() - start_time
    successful_crops = sum(1 for r in image_results if r["Plate_Number"])
    print("=" * 70, flush=True)
    print("OMERTA OCR PIPELINE COMPLETED", flush=True)
    print("=" * 70, flush=True)
    print(f"Total Plate Images Processed: {len(image_results)} in {elapsed_total:.1f}s", flush=True)
    print(f"Plate Images with OCR:        {successful_crops}", flush=True)
    print(f"Vehicles Successfully Mapped: {len(vehicle_summary)}", flush=True)
    print(flush=True)
    print(f"Image Results CSV:   {OUTPUT_CSV}", flush=True)
    print(f"Vehicle Summary CSV: {SUMMARY_CSV}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    execute_ocr_pipeline()