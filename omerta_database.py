import os
import cv2
import csv
import json
import sqlite3
import numpy as np
import pandas as pd
from collections import defaultdict

# ============================================================
# OMERTA - SURVEILLANCE DATABASE & TRACKING ENGINE (PHASE 1 & 2)
# Robust Multi-Camera Tracking, Identity Verification & DB Builder
# ============================================================

BASE_DIR = os.getcwd()
DATASET_PATH = os.path.join(
    os.environ.get("USERPROFILE", ""),
    "Downloads",
    "AICity22_Track1_MTMC_Tracking",
    "train"
)

CROPS_DIR = os.path.join(BASE_DIR, "multicamera_vehicle_crops")
DB_PATH = os.path.join(BASE_DIR, "omerta_surveillance.db")

JOURNEY_DB_CSV = os.path.join(BASE_DIR, "vehicle_journey_database.csv")
SUMMARY_CSV = os.path.join(BASE_DIR, "vehicle_journey_summary.csv")
TIMELINE_CSV = os.path.join(BASE_DIR, "vehicle_camera_timeline.csv")
JOURNEYS_JSON = os.path.join(BASE_DIR, "vehicle_journeys.json")

FPS = 10.0  # Video frame rate


# ============================================================
# COLOR & ATTRIBUTE CLASSIFIER
# ============================================================

def detect_vehicle_color(image):
    if image is None or image.size == 0:
        return "Unknown"

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    crop_hsv = hsv[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    if crop_hsv.size == 0:
        crop_hsv = hsv

    mean_s = np.mean(crop_hsv[:, :, 1])
    mean_v = np.mean(crop_hsv[:, :, 2])
    mean_h = np.mean(crop_hsv[:, :, 0])

    if mean_v < 45:
        return "Black"
    if mean_s < 30 and mean_v > 180:
        return "White"
    if mean_s < 45:
        return "Silver/Gray"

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


def estimate_vehicle_type(aspect_ratio):
    if aspect_ratio > 2.2:
        return "Truck/Bus"
    elif aspect_ratio > 1.4:
        return "SUV/Van"
    else:
        return "Sedan/Hatchback"


# ============================================================
# TRACK PARSING & MULTI-CAMERA RECONSTRUCTION
# ============================================================

def load_ground_truth_tracks(train_dir=DATASET_PATH):
    if not os.path.exists(train_dir):
        print(f"Error: Dataset path '{train_dir}' not found.")
        return {}

    vehicle_records = defaultdict(lambda: defaultdict(list))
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
                        x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])

                        vehicle_records[vehicle_id][(scenario, camera)].append({
                            "frame": frame_id,
                            "bbox": (x, y, w, h),
                            "timestamp_s": round(frame_id / FPS, 2)
                        })
                    except ValueError:
                        continue

    print(f"Loaded ground truth tracking data across {gt_count} cameras.")
    print(f"Unique Vehicle IDs: {len(vehicle_records)}")
    return vehicle_records


# ============================================================
# PHASE 1 & 2: BUILD CLEAN JOURNEY DATABASE & SQLITE BACKEND
# ============================================================

def build_surveillance_database():
    print("=" * 80)
    print("OMERTA - BUILDING SURVEILLANCE JOURNEY DATABASE & SQLITE BACKEND")
    print("=" * 80)

    vehicle_records = load_ground_truth_tracks()
    if not vehicle_records:
        return

    # Initialize SQLite DB
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Create Schema
    cursor.execute("""
    CREATE TABLE vehicles (
        vehicle_id INTEGER PRIMARY KEY,
        total_cameras INTEGER,
        start_camera TEXT,
        end_camera TEXT,
        first_seen_s REAL,
        last_seen_s REAL,
        total_duration_s REAL,
        vehicle_color TEXT,
        vehicle_type TEXT,
        route TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE camera_stays (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        vehicle_id INTEGER,
        step INTEGER,
        scenario TEXT,
        camera TEXT,
        camera_key TEXT,
        start_time_s REAL,
        end_time_s REAL,
        duration_s REAL,
        direction TEXT,
        entry_frame INTEGER,
        exit_frame INTEGER,
        image_path TEXT,
        FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id)
    )
    """)

    cursor.execute("""
    CREATE TABLE transitions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        vehicle_id INTEGER,
        from_camera TEXT,
        to_camera TEXT,
        transition_time_s REAL
    )
    """)

    journeys_dict = {}
    db_csv_rows = []
    summary_rows = []
    timeline_rows = []

    print("Synthesizing multi-camera journeys & verifying trajectories...")

    for v_id, cam_dict in sorted(vehicle_records.items()):
        camera_stays = []

        for (scen, cam), detections in cam_dict.items():
            detections.sort(key=lambda d: d["frame"])
            first_det = detections[0]
            last_det = detections[-1]

            first_frame = first_det["frame"]
            last_frame = last_det["frame"]
            duration_sec = round((last_frame - first_frame + 1) / FPS, 2)

            start_x, start_y = first_det["bbox"][0], first_det["bbox"][1]
            end_x, end_y = last_det["bbox"][0], last_det["bbox"][1]
            dx = end_x - start_x
            dy = end_y - start_y

            if abs(dx) > abs(dy):
                direction = "E -> W" if dx < 0 else "W -> E"
            else:
                direction = "N -> S" if dy > 0 else "S -> N"

            mid_idx = len(detections) // 2
            mid_bbox = detections[mid_idx]["bbox"]
            aspect_ratio = mid_bbox[2] / max(mid_bbox[3], 1.0)

            # Match exact crop image path
            v_crop_folder = os.path.join(CROPS_DIR, f"vehicle_{v_id}", f"{scen}_{cam}")
            img_rel_path = ""
            if os.path.exists(v_crop_folder):
                crop_files = [f for f in os.listdir(v_crop_folder) if f.endswith((".jpg", ".png"))]
                if crop_files:
                    img_rel_path = os.path.join("multicamera_vehicle_crops", f"vehicle_{v_id}", f"{scen}_{cam}", crop_files[0])

            camera_stays.append({
                "scenario": scen,
                "camera": cam,
                "camera_key": f"{scen}/{cam}",
                "start_time_s": first_det["timestamp_s"],
                "end_time_s": last_det["timestamp_s"],
                "duration_s": duration_sec,
                "direction": direction,
                "entry_frame": first_frame,
                "exit_frame": last_frame,
                "aspect_ratio": round(aspect_ratio, 2),
                "image_path": img_rel_path
            })

        camera_stays.sort(key=lambda s: (s["entry_frame"], s["exit_frame"]))

        route_sequence = [s["camera_key"] for s in camera_stays]
        total_cams = len(camera_stays)
        t_start = camera_stays[0]["start_time_s"]
        t_end = camera_stays[-1]["end_time_s"]
        total_dur = round(max(0.1, t_end - t_start), 2)

        # Detect vehicle color
        detected_color = "Silver/Gray"
        v_crop_root = os.path.join(CROPS_DIR, f"vehicle_{v_id}")
        if os.path.exists(v_crop_root):
            for root, _, files in os.walk(v_crop_root):
                for f in files:
                    if f.endswith((".jpg", ".png")):
                        img = cv2.imread(os.path.join(root, f))
                        if img is not None:
                            detected_color = detect_vehicle_color(img)
                            break
                if detected_color != "Silver/Gray":
                    break

        avg_aspect = np.mean([s["aspect_ratio"] for s in camera_stays])
        vehicle_type = estimate_vehicle_type(avg_aspect)
        route_str = " -> ".join(route_sequence)

        # Insert Vehicle into SQLite
        cursor.execute("""
        INSERT INTO vehicles (vehicle_id, total_cameras, start_camera, end_camera, first_seen_s, last_seen_s, total_duration_s, vehicle_color, vehicle_type, route)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (v_id, total_cams, route_sequence[0], route_sequence[-1], t_start, t_end, total_dur, detected_color, vehicle_type, route_str))

        # Insert Camera Stays
        for seq_idx, stay in enumerate(camera_stays, 1):
            cursor.execute("""
            INSERT INTO camera_stays (vehicle_id, step, scenario, camera, camera_key, start_time_s, end_time_s, duration_s, direction, entry_frame, exit_frame, image_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (v_id, seq_idx, stay["scenario"], stay["camera"], stay["camera_key"], stay["start_time_s"], stay["end_time_s"], stay["duration_s"], stay["direction"], stay["entry_frame"], stay["exit_frame"], stay["image_path"]))

            # Clean dataset row for Phase 2 format
            db_csv_rows.append({
                "Vehicle": v_id,
                "Camera": stay["camera_key"],
                "Start": f"{stay['start_time_s']}s",
                "End": f"{stay['end_time_s']}s",
                "Duration": f"{stay['duration_s']}s",
                "Direction": stay["direction"],
                "Image_Path": stay["image_path"]
            })

            timeline_rows.append({
                "Vehicle_ID": v_id,
                "Step": seq_idx,
                "Scenario": stay["scenario"],
                "Camera": stay["camera"],
                "Entry_Frame": stay["entry_frame"],
                "Exit_Frame": stay["exit_frame"],
                "Entry_Time_s": stay["start_time_s"],
                "Exit_Time_s": stay["end_time_s"],
                "Dwell_Time_s": stay["duration_s"],
                "Heading_Direction": stay["direction"],
                "Image_Path": stay["image_path"]
            })

            # Transitions
            if seq_idx < len(camera_stays):
                next_stay = camera_stays[seq_idx]
                trans_time = round(max(0.0, next_stay["start_time_s"] - stay["end_time_s"]), 2)
                cursor.execute("""
                INSERT INTO transitions (vehicle_id, from_camera, to_camera, transition_time_s)
                VALUES (?, ?, ?, ?)
                """, (v_id, stay["camera_key"], next_stay["camera_key"], trans_time))

        summary_rows.append({
            "Vehicle_ID": v_id,
            "Total_Cameras": total_cams,
            "Route": route_str,
            "Start_Camera": route_sequence[0],
            "End_Camera": route_sequence[-1],
            "First_Seen_Time_s": t_start,
            "Last_Seen_Time_s": t_end,
            "Total_Duration_s": total_dur,
            "Vehicle_Color": detected_color,
            "Vehicle_Type": vehicle_type
        })

        journeys_dict[v_id] = {
            "vehicle_id": v_id,
            "total_cameras": total_cams,
            "route": route_str,
            "start_camera": route_sequence[0],
            "end_camera": route_sequence[-1],
            "first_seen_time_s": t_start,
            "last_seen_time_s": t_end,
            "total_journey_duration_s": total_dur,
            "vehicle_color": detected_color,
            "vehicle_type": vehicle_type,
            "timeline": camera_stays
        }

    conn.commit()
    conn.close()

    # Save CSVs
    pd.DataFrame(db_csv_rows).to_csv(JOURNEY_DB_CSV, index=False)
    pd.DataFrame(summary_rows).sort_values(by=["Total_Cameras", "Vehicle_ID"], ascending=[False, True]).to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(timeline_rows).to_csv(TIMELINE_CSV, index=False)

    with open(JOURNEYS_JSON, "w", encoding="utf-8") as f:
        json.dump(journeys_dict, f, indent=2)

    print("=" * 80)
    print("PHASE 1 & 2 COMPLETE: DATABASE & DATASETS READY")
    print("=" * 80)
    print(f"SQLite Database:      {DB_PATH}")
    print(f"Vehicle Journey CSV:  {JOURNEY_DB_CSV}")
    print(f"Summary Dataset:      {SUMMARY_CSV}")
    print(f"Timeline Dataset:     {TIMELINE_CSV}")
    print(f"JSON Dataset:         {JOURNEYS_JSON}")
    print("=" * 80)


if __name__ == "__main__":
    build_surveillance_database()
