import os
import sys
import cv2
import json
import numpy as np
from collections import defaultdict

# ============================================================
# OMERTA - SURVEILLANCE FRAME STREAMING ENGINE
# Renders annotated frames with HUD, boxes & trajectories for browser playback
# ============================================================

BASE_DIR = os.getcwd()
TRAIN_DIR = os.path.join(os.environ["USERPROFILE"], "Downloads", "AICity22_Track1_MTMC_Tracking", "train")
FRAMES_DIR = os.path.join(BASE_DIR, "annotated_frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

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
    frames_data = defaultdict(list)
    if not os.path.exists(gt_path):
        return frames_data

    with open(gt_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                fid = int(float(parts[0]))
                vid = int(float(parts[1]))
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                frames_data[fid].append({
                    "vehicle_id": vid,
                    "bbox": (int(x), int(y), int(w), int(h)),
                    "center": (int(x + w / 2), int(y + h))
                })
            except Exception:
                continue
    return frames_data


def draw_hud(frame, camera_key, frame_num, num_vehicles, fps=10.0):
    fh, fw = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, 56), (11, 17, 32), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.line(frame, (0, 56), (fw, 56), (56, 189, 248), 1)

    t_sec = frame_num / fps
    cv2.putText(frame, "OMERTA AI SURVEILLANCE", (16, 24), cv2.FONT_HERSHEY_DUPLEX, 0.6, (56, 189, 248), 1, cv2.LINE_AA)
    cv2.putText(frame, f"CAM: {camera_key}", (16, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (226, 232, 240), 1, cv2.LINE_AA)

    stat_text = f"T+{t_sec:.1f}s  |  FRAME: {frame_num:04d}  |  ACTIVE: {num_vehicles}"
    (tw, _), _ = cv2.getTextSize(stat_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(frame, stat_text, (fw - tw - 16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA)


def render_camera_frames(scen, cam, max_frames=350, scale=0.45):
    camera_key = f"{scen}/{cam}"
    cam_id_slug = f"{scen}_{cam}"
    cam_dir = os.path.join(TRAIN_DIR, scen, cam)
    vdo_path = os.path.join(cam_dir, "vdo.avi")
    gt_path = os.path.join(cam_dir, "gt", "gt.txt")

    if not (os.path.exists(vdo_path) and os.path.exists(gt_path)):
        return None

    frames_data = parse_ground_truth(gt_path)
    if not frames_data:
        return None

    cap = cv2.VideoCapture(vdo_path)
    if not cap.isOpened():
        return None

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(total_f, max_frames)

    dest_folder = os.path.join(FRAMES_DIR, cam_id_slug)
    os.makedirs(dest_folder, exist_ok=True)

    print(f"Rendering {camera_key} -> {dest_folder} ({target_frames} frames)...")

    trajectories = defaultdict(list)
    current_frame = 0
    exported_count = 0

    while cap.isOpened() and current_frame < target_frames:
        ret, frame = cap.read()
        if not ret:
            break
        current_frame += 1

        fh, fw = frame.shape[:2]
        out_w = int(fw * scale)
        out_h = int(fh * scale)
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        dets = frames_data.get(current_frame, [])
        active_vids = set()

        for d in dets:
            vid = d["vehicle_id"]
            active_vids.add(vid)
            cx, cy = int(d["center"][0] * scale), int(d["center"][1] * scale)
            trajectories[vid].append((cx, cy))
            if len(trajectories[vid]) > 30:
                trajectories[vid].pop(0)

        # 1. Trajectory tails
        for vid, pts in trajectories.items():
            if vid not in active_vids and len(pts) > 0:
                pts.pop(0)
            if len(pts) < 2:
                continue
            color = get_color_for_id(vid)
            for i in range(1, len(pts)):
                thickness = int(np.interp(i, [1, len(pts)], [1, 3]))
                cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
            cv2.circle(frame, pts[-1], 3, color, -1, cv2.LINE_AA)

        # 2. Bounding boxes & ID headers
        for d in dets:
            vid = d["vehicle_id"]
            color = get_color_for_id(vid)
            bx, by, bw, bh = d["bbox"]
            x1, y1 = int(bx * scale), int(by * scale)
            x2, y2 = int((bx + bw) * scale), int((by + bh) * scale)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            cl = min(12, int(bw * scale // 4), int(bh * scale // 4))
            cv2.line(frame, (x1, y1), (x1 + cl, y1), (255, 255, 255), 2)
            cv2.line(frame, (x1, y1), (x1, y1 + cl), (255, 255, 255), 2)
            cv2.line(frame, (x2, y2), (x2 - cl, y2), (255, 255, 255), 2)
            cv2.line(frame, (x2, y2), (x2, y2 - cl), (255, 255, 255), 2)

            label = f"Vehicle #{vid}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.4, 1)
            py1 = max(0, y1 - lh - 6)
            py2 = y1
            cv2.rectangle(frame, (x1, py1), (x1 + lw + 8, py2), color, -1)
            cv2.putText(frame, label, (x1 + 4, py2 - 3), cv2.FONT_HERSHEY_DUPLEX, 0.4, (15, 23, 42), 1, cv2.LINE_AA)

        # 3. HUD
        draw_hud(frame, camera_key, current_frame, len(dets), orig_fps)

        # Save frame as JPEG
        out_fname = f"frame_{current_frame:04d}.jpg"
        out_fpath = os.path.join(dest_folder, out_fname)
        cv2.imwrite(out_fpath, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        exported_count += 1

    cap.release()
    print(f"[OK] {camera_key}: exported {exported_count} frames to {dest_folder}")

    return {
        "camera_key": camera_key,
        "cam_slug": cam_id_slug,
        "total_frames": exported_count,
        "fps": orig_fps,
        "frame_folder": f"annotated_frames/{cam_id_slug}"
    }


def main():
    print("=" * 80)
    print("OMERTA - RENDERING SURVEILLANCE FRAMES")
    print("=" * 80)

    # Key surveillance corridor cameras focusing on high-traffic & multi-camera vehicles (e.g. #260, #263, #264, #265)
    key_cams = [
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
    for scen, cam in key_cams:
        res = render_camera_frames(scen, cam, max_frames=350, scale=0.45)
        if res:
            manifest.append(res)

    manifest_path = os.path.join(BASE_DIR, "data", "frame_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[OK] All frames rendered! Manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
