import os
import sys
import cv2
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# ============================================================
# OMERTA - VIDEO TRACKING & TRAJECTORY OVERLAY ENGINE
# Phases 1-6: Real-time Bounding Boxes, IDs, Trajectory Trails
# ============================================================

BASE_DIR = os.getcwd()
TRAIN_DIR = os.path.join(os.environ["USERPROFILE"], "Downloads", "AICity22_Track1_MTMC_Tracking", "train")
OUTPUT_DIR = os.path.join(BASE_DIR, "annotated_videos")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Color palette for distinct vehicle IDs (BGR)
PALETTE = [
    (248, 189, 56),   # Cyan
    (52, 211, 153),   # Emerald
    (245, 158, 11),   # Amber
    (129, 140, 248),  # Indigo
    (244, 114, 182),  # Pink
    (168, 85, 247),   # Purple
    (56, 189, 248),   # Sky blue
    (251, 146, 60),   # Orange
    (74, 222, 128),   # Lime
    (232, 121, 249),  # Fuchsia
]

def get_color_for_id(vid):
    return PALETTE[int(vid) % len(PALETTE)]


def parse_ground_truth(gt_path):
    """
    Parse AICity gt.txt
    Format: <frame>, <target_id>, <bbox_left>, <bbox_top>, <bbox_width>, <bbox_height>, <conf>, <x>, <y>, <z>
    """
    frames_data = defaultdict(list)
    raw_records = []
    if not os.path.exists(gt_path):
        return frames_data, raw_records

    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                fid = int(float(parts[0]))
                vid = int(float(parts[1]))
                x, y, w, h = float(parts[1+1]), float(parts[2+1]), float(parts[3+1]), float(parts[4+1])
                frames_data[fid].append({
                    "vehicle_id": vid,
                    "bbox": (int(x), int(y), int(w), int(h)),
                    "center": (int(x + w / 2), int(y + h))  # bottom-center on road
                })
                raw_records.append({
                    "frame": fid,
                    "vehicle_id": vid,
                    "x": x, "y": y, "width": w, "height": h
                })
            except Exception:
                continue
    return frames_data, raw_records


def draw_hud(frame, camera_key, frame_num, num_vehicles, fps=10.0):
    """Render a clean top HUD overlay."""
    fh, fw = frame.shape[:2]
    
    # Top overlay bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, 60), (11, 17, 32), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Top border line
    cv2.line(frame, (0, 60), (fw, 60), (56, 189, 248), 1)

    # Title & Cam info
    t_sec = frame_num / fps
    cv2.putText(frame, "OMERTA AI SURVEILLANCE", (20, 26), cv2.FONT_HERSHEY_DUPLEX, 0.65, (56, 189, 248), 1, cv2.LINE_AA)
    cv2.putText(frame, f"CAM: {camera_key}", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

    # Right stats
    stat_text = f"TIME: T+{t_sec:.1f}s  |  FRAME: {frame_num:04d}  |  ACTIVE TARGETS: {num_vehicles}"
    (tw, _), _ = cv2.getTextSize(stat_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, stat_text, (fw - tw - 25, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 163, 184), 1, cv2.LINE_AA)


def render_camera_video(scen, cam, max_frames=None, scale=0.5):
    """
    Renders video with bounding boxes, vehicle IDs, and trajectory trails.
    """
    camera_key = f"{scen}/{cam}"
    cam_dir = os.path.join(TRAIN_DIR, scen, cam)
    vdo_path = os.path.join(cam_dir, "vdo.avi")
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")

    if not (os.path.exists(vdo_path) and os.path.exists(gt_path)):
        print(f"Skipping {camera_key}: video or GT not found.")
        return None

    frames_data, raw_records = parse_ground_truth(gt_path)
    if not frames_data:
        print(f"No GT records for {camera_key}")
        return None

    cap = cv2.VideoCapture(vdo_path)
    if not cap.isOpened():
        print(f"Failed to open video: {vdo_path}")
        return None

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_w = int(orig_w * scale)
    out_h = int(orig_h * scale)

    out_filename_mp4 = f"{scen}_{cam}_tracking.mp4"
    out_path_mp4 = os.path.join(OUTPUT_DIR, out_filename_mp4)

    # Use mp4v codec for browser compatibility
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(out_path_mp4, fourcc, orig_fps, (out_w, out_h))

    print(f"\nProcessing {camera_key}: {total_f} frames, output resolution: {out_w}x{out_h} @ {orig_fps} FPS...")

    # Trajectory history per vehicle: {vid: [(x, y), ...]}
    trajectories = defaultdict(list)
    current_frame = 0

    target_frames = min(total_f, max_frames) if max_frames else total_f

    while cap.isOpened() and current_frame < target_frames:
        ret, frame = cap.read()
        if not ret:
            break
        current_frame += 1

        # Resize for web performance
        if scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        dets = frames_data.get(current_frame, [])

        # Update trajectory history
        active_vids = set()
        for d in dets:
            vid = d["vehicle_id"]
            active_vids.add(vid)
            # Scale coordinates
            cx, cy = int(d["center"][0] * scale), int(d["center"][1] * scale)
            trajectories[vid].append((cx, cy))
            if len(trajectories[vid]) > 40:  # keep last 40 points
                trajectories[vid].pop(0)

        # 1. Draw Trajectory Trails on Road
        for vid, pts in trajectories.items():
            if vid not in active_vids and len(pts) > 0:
                pts.pop(0)  # fade out inactive trails
            if len(pts) < 2:
                continue
            color = get_color_for_id(vid)
            for i in range(1, len(pts)):
                thickness = int(np.interp(i, [1, len(pts)], [1, 3]))
                cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
            # Draw trail head point
            cv2.circle(frame, pts[-1], 4, color, -1, cv2.LINE_AA)

        # 2. Draw Bounding Boxes and ID Tags
        for d in dets:
            vid = d["vehicle_id"]
            color = get_color_for_id(vid)
            bx, by, bw, bh = d["bbox"]
            x1 = int(bx * scale)
            y1 = int(by * scale)
            x2 = int((bx + bw) * scale)
            y2 = int((by + bh) * scale)

            # Main bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # Corner accents
            corner_len = min(15, bw * scale // 4, bh * scale // 4)
            cl = int(corner_len)
            cv2.line(frame, (x1, y1), (x1 + cl, y1), (255, 255, 255), 3)
            cv2.line(frame, (x1, y1), (x1, y1 + cl), (255, 255, 255), 3)
            cv2.line(frame, (x2, y2), (x2 - cl, y2), (255, 255, 255), 3)
            cv2.line(frame, (x2, y2), (x2, y2 - cl), (255, 255, 255), 3)

            # Header pill with Vehicle ID
            label = f"Vehicle #{vid}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            pill_y1 = max(0, y1 - lh - 8)
            pill_y2 = y1
            cv2.rectangle(frame, (x1, pill_y1), (x1 + lw + 12, pill_y2), color, -1)
            cv2.putText(frame, label, (x1 + 6, pill_y2 - 4), cv2.FONT_HERSHEY_DUPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)

        # 3. Draw HUD
        draw_hud(frame, camera_key, current_frame, len(dets), orig_fps)

        out_writer.write(frame)

        if current_frame % 50 == 0:
            print(f"  Frame {current_frame}/{target_frames}...")

    cap.release()
    out_writer.release()
    print(f"[OK] Generated: {out_path_mp4} ({os.path.getsize(out_path_mp4):,} bytes)")

    return {
        "camera_key": camera_key,
        "scen": scen,
        "cam": cam,
        "video_file": out_filename_mp4,
        "total_frames": current_frame,
        "duration_s": round(current_frame / orig_fps, 2),
        "total_records": len(raw_records)
    }


def generate_all_key_cameras():
    print("=" * 80)
    print("OMERTA - VIDEO OVERLAY & TRAJECTORY RENDER ENGINE")
    print("=" * 80)

    # Key surveillance corridor cameras focusing on high-traffic & multi-camera vehicles (e.g. #260, #263, #264, #265)
    key_cameras = [
        ("S04", "c021"),
        ("S04", "c018"),
        ("S04", "c016"),
        ("S04", "c017"),
        ("S04", "c019"),
        ("S04", "c020"),
        ("S04", "c022"),
        ("S04", "c026"),
        ("S04", "c033"),
        ("S01", "c001"),
        ("S01", "c002"),
        ("S01", "c003"),
        ("S01", "c004"),
        ("S01", "c005"),
    ]

    manifest = []
    all_tracking_records = []

    for scen, cam in key_cameras:
        res = render_camera_video(scen, cam, scale=0.5)
        if res:
            manifest.append(res)

    # Write manifest for the web dashboard
    manifest_path = os.path.join(DATA_DIR, "video_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Export tracking_results.csv and provenance records
    print("\nWriting tracking results and trajectory records for audit provenance...")
    df_manifest = pd.DataFrame(manifest)
    df_manifest.to_csv(os.path.join(DATA_DIR, "tracking_videos_summary.csv"), index=False)

    print(f"\n[OK] Video Tracking Pipeline Completed! Manifest saved: {manifest_path}")


if __name__ == "__main__":
    generate_all_key_cameras()
