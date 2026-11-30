import os
import cv2
import csv
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# ============================================================
# OMERTA - CROSS-CAMERA VEHICLE TRACKING & MOVEMENT HISTORY
# Multi-Camera Spatio-Temporal Trajectory & Journey Reconstruction
# ============================================================

BASE_DIR = os.getcwd()
DATASET_PATH = os.path.join(
    os.environ.get("USERPROFILE", ""),
    "Downloads",
    "AICity22_Track1_MTMC_Tracking",
    "train"
)

CROPS_DIR = os.path.join(BASE_DIR, "multicamera_vehicle_crops")
OUTPUT_DIR = os.path.join(BASE_DIR, "journey_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUMMARY_CSV = os.path.join(BASE_DIR, "vehicle_journey_summary.csv")
TIMELINE_CSV = os.path.join(BASE_DIR, "vehicle_camera_timeline.csv")
JOURNEYS_JSON = os.path.join(BASE_DIR, "vehicle_journeys.json")

FPS = 10.0  # AI City Challenge video frame rate


# ============================================================
# VEHICLE COLOR & ATTRIBUTE EXTRACTOR
# ============================================================

def detect_vehicle_color(image):
    """
    Identifies dominant vehicle color using HSV color quantization.
    """
    if image is None or image.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Exclude image borders to focus on vehicle body
    h, w = hsv.shape[:2]
    crop_hsv = hsv[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    if crop_hsv.size == 0:
        crop_hsv = hsv

    h_channel = crop_hsv[:, :, 0]
    s_channel = crop_hsv[:, :, 1]
    v_channel = crop_hsv[:, :, 2]

    mean_s = np.mean(s_channel)
    mean_v = np.mean(v_channel)

    # Achromatic checks
    if mean_v < 50:
        return "Black"
    if mean_s < 35 and mean_v > 175:
        return "White"
    if mean_s < 45:
        return "Silver/Gray"

    # Chromatic checks based on Hue (0-180 in OpenCV)
    mean_h = np.mean(h_channel)
    if (0 <= mean_h <= 10) or (165 <= mean_h <= 180):
        return "Red"
    elif 11 <= mean_h <= 25:
        return "Orange/Brown"
    elif 26 <= mean_h <= 40:
        return "Yellow"
    elif 41 <= mean_h <= 85:
        return "Green"
    elif 86 <= mean_h <= 135:
        return "Blue"
    elif 136 <= mean_h <= 164:
        return "Purple"

    return "Silver/Gray"


def estimate_vehicle_type(aspect_ratio, avg_area):
    """
    Estimates vehicle classification based on aspect ratio & bounding box geometry.
    """
    if aspect_ratio > 2.2:
        return "Truck/Bus"
    elif aspect_ratio > 1.4:
        return "SUV/Van"
    else:
        return "Sedan/Hatchback"


# ============================================================
# LOAD MULTI-CAMERA GROUND TRUTH & TRACK DATA
# ============================================================

def load_all_camera_tracks(train_dir=DATASET_PATH):
    """
    Scans scenarios (S01, S03, S04) and parses MOT ground truth.
    """
    if not os.path.exists(train_dir):
        print(f"Warning: Dataset path '{train_dir}' not found.")
        return {}

    # vehicle_data[vehicle_id][(scenario, camera)] = list of detections
    vehicle_records = defaultdict(lambda: defaultdict(list))

    print(f"Loading trajectory tracking data from: {train_dir}")
    gt_count = 0

    for scenario in sorted(os.listdir(train_dir)):
        scen_path = os.path.join(train_dir, scenario)
        if not os.path.isdir(scen_path):
            continue

        for camera in sorted(os.listdir(scen_path)):
            cam_path = os.path.join(scen_path, camera)
            if not os.path.isdir(cam_path):
                continue

            gt_file = os.path.join(cam_path, "gt", "gt.txt")
            if not os.path.exists(gt_file):
                continue

            gt_count += 1
            with open(gt_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    try:
                        frame_id = int(float(parts[0]))
                        vehicle_id = int(float(parts[1]))
                        x = float(parts[2])
                        y = float(parts[3])
                        w = float(parts[4])
                        h = float(parts[5])

                        vehicle_records[vehicle_id][(scenario, camera)].append({
                            "frame": frame_id,
                            "bbox": (x, y, w, h),
                            "timestamp_s": round(frame_id / FPS, 2)
                        })
                    except ValueError:
                        continue

    print(f"Loaded ground truth across {gt_count} cameras.")
    print(f"Total Unique Vehicle IDs discovered: {len(vehicle_records)}")
    return vehicle_records


# ============================================================
# RECONSTRUCT VEHICLE JOURNEY & MOVEMENT HISTORY
# ============================================================

def build_vehicle_journeys(vehicle_records):
    """
    Reconstructs chronological multi-camera journey milestones for every vehicle.
    """
    journeys = {}
    timeline_rows = []
    summary_rows = []

    print("Reconstructing chronological vehicle journeys...")

    for v_id, cam_dict in sorted(vehicle_records.items()):
        camera_stays = []

        for (scen, cam), detections in cam_dict.items():
            detections.sort(key=lambda d: d["frame"])
            first_det = detections[0]
            last_det = detections[-1]

            first_frame = first_det["frame"]
            last_frame = last_det["frame"]
            duration_frames = last_frame - first_frame + 1
            duration_sec = round(duration_frames / FPS, 2)

            # Motion trajectory analysis in camera frame
            start_x, start_y = first_det["bbox"][0], first_det["bbox"][1]
            end_x, end_y = last_det["bbox"][0], last_det["bbox"][1]
            dx = end_x - start_x
            dy = end_y - start_y

            if abs(dx) > abs(dy):
                direction = "West-to-East" if dx > 0 else "East-to-West"
            else:
                direction = "North-to-South" if dy > 0 else "South-to-North"

            # Representative bounding box
            mid_idx = len(detections) // 2
            mid_bbox = detections[mid_idx]["bbox"]
            aspect_ratio = mid_bbox[2] / max(mid_bbox[3], 1.0)

            camera_stays.append({
                "scenario": scen,
                "camera": cam,
                "camera_key": f"{scen}/{cam}",
                "first_frame": first_frame,
                "last_frame": last_frame,
                "entry_time_s": first_det["timestamp_s"],
                "exit_time_s": last_det["timestamp_s"],
                "dwell_time_s": duration_sec,
                "num_detections": len(detections),
                "direction": direction,
                "aspect_ratio": round(aspect_ratio, 2),
                "representative_frame": detections[mid_idx]["frame"],
                "representative_bbox": [round(c, 1) for c in mid_bbox]
            })

        # Sort camera stays chronologically by entry frame
        camera_stays.sort(key=lambda s: (s["first_frame"], s["last_frame"]))

        # Calculate inter-camera travel transitions
        route_sequence = [s["camera_key"] for s in camera_stays]
        total_cameras = len(camera_stays)
        journey_start_frame = camera_stays[0]["first_frame"]
        journey_end_frame = camera_stays[-1]["last_frame"]
        total_journey_time_s = round((journey_end_frame - journey_start_frame + 1) / FPS, 2)

        # Detect vehicle color from existing crops if available
        v_crop_dir = os.path.join(CROPS_DIR, f"vehicle_{v_id}")
        detected_color = "Unknown"
        if os.path.exists(v_crop_dir):
            for root, _, files in os.walk(v_crop_dir):
                for f in files:
                    if f.endswith((".jpg", ".png")):
                        sample_img = cv2.imread(os.path.join(root, f))
                        if sample_img is not None:
                            detected_color = detect_vehicle_color(sample_img)
                            break
                if detected_color != "Unknown":
                    break

        avg_aspect = np.mean([s["aspect_ratio"] for s in camera_stays])
        vehicle_type = estimate_vehicle_type(avg_aspect, 0)

        journey_obj = {
            "vehicle_id": v_id,
            "total_cameras": total_cameras,
            "is_multi_camera": total_cameras >= 2,
            "route": " -> ".join(route_sequence),
            "start_camera": route_sequence[0],
            "end_camera": route_sequence[-1],
            "first_seen_frame": journey_start_frame,
            "last_seen_frame": journey_end_frame,
            "first_seen_time_s": camera_stays[0]["entry_time_s"],
            "last_seen_time_s": camera_stays[-1]["exit_time_s"],
            "total_journey_duration_s": total_journey_time_s,
            "vehicle_color": detected_color,
            "vehicle_type": vehicle_type,
            "timeline": camera_stays
        }

        journeys[v_id] = journey_obj

        # Build Summary CSV row
        summary_rows.append({
            "Vehicle_ID": v_id,
            "Total_Cameras": total_cameras,
            "Route": journey_obj["route"],
            "Start_Camera": journey_obj["start_camera"],
            "End_Camera": journey_obj["end_camera"],
            "First_Seen_Time_s": journey_obj["first_seen_time_s"],
            "Last_Seen_Time_s": journey_obj["last_seen_time_s"],
            "Total_Duration_s": total_journey_time_s,
            "Vehicle_Color": detected_color,
            "Vehicle_Type": vehicle_type
        })

        # Build Timeline CSV rows
        for seq_idx, stay in enumerate(camera_stays, 1):
            timeline_rows.append({
                "Vehicle_ID": v_id,
                "Step": seq_idx,
                "Scenario": stay["scenario"],
                "Camera": stay["camera"],
                "Entry_Frame": stay["first_frame"],
                "Exit_Frame": stay["last_frame"],
                "Entry_Time_s": stay["entry_time_s"],
                "Exit_Time_s": stay["exit_time_s"],
                "Dwell_Time_s": stay["dwell_time_s"],
                "Heading_Direction": stay["direction"],
                "Frame_Count": stay["num_detections"]
            })

    # Save to CSV and JSON
    df_sum = pd.DataFrame(summary_rows)
    df_sum = df_sum.sort_values(by=["Total_Cameras", "Vehicle_ID"], ascending=[False, True])
    df_sum.to_csv(SUMMARY_CSV, index=False)

    df_time = pd.DataFrame(timeline_rows)
    df_time.to_csv(TIMELINE_CSV, index=False)

    with open(JOURNEYS_JSON, "w", encoding="utf-8") as f:
        json.dump(journeys, f, indent=2)

    print("=" * 70)
    print("CROSS-CAMERA TRACKING & JOURNEY RECONSTRUCTION COMPLETE")
    print("=" * 70)
    print(f"Total Vehicles Processed:          {len(journeys)}")
    multi_cam_count = sum(1 for j in journeys.values() if j["is_multi_camera"])
    print(f"Multi-Camera Vehicles (>1 camera): {multi_cam_count}")
    print()
    print(f"Journey Summary CSV:  {SUMMARY_CSV}")
    print(f"Camera Timeline CSV:  {TIMELINE_CSV}")
    print(f"Structured JSON:      {JOURNEYS_JSON}")
    print("=" * 70)
    return journeys


if __name__ == "__main__":
    records = load_all_camera_tracks()
    if records:
        build_vehicle_journeys(records)
