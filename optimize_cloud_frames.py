import os
import json
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(BASE_DIR, "annotated_frames")
MANIFEST_PATH = os.path.join(BASE_DIR, "data", "frame_manifest.json")

manifest = {}

for cam_folder in sorted(os.listdir(FRAMES_DIR)):
    cam_path = os.path.join(FRAMES_DIR, cam_folder)
    if not os.path.isdir(cam_path):
        continue

    files = sorted([f for f in os.listdir(cam_path) if f.endswith(".jpg")])
    if not files:
        continue

    # Select every 2nd or 3rd frame to keep ~50-80 smooth frames per camera
    step = max(1, len(files) // 60)
    selected = files[::step][:60]

    # Re-save selected frames with web compression
    for idx, f in enumerate(selected):
        new_name = f"frame_{idx+1:04d}.jpg"
        old_file = os.path.join(cam_path, f)
        temp_file = os.path.join(cam_path, f"temp_{idx+1:04d}.jpg")

        img = Image.open(old_file)
        img = img.resize((640, 360), Image.Resampling.LANCZOS)
        img.save(temp_file, "JPEG", quality=65, optimize=True)

    # Delete original uncompressed files in folder
    for f in files:
        try:
            os.remove(os.path.join(cam_path, f))
        except:
            pass

    # Rename temp to final
    temp_files = sorted([f for f in os.listdir(cam_path) if f.startswith("temp_")])
    for f in temp_files:
        final_name = f.replace("temp_", "frame_")
        os.rename(os.path.join(cam_path, f), os.path.join(cam_path, final_name))

    manifest[cam_folder] = {
        "count": len(temp_files),
        "fps": 5,
        "width": 640,
        "height": 360
    }
    print(f"Compressed {cam_folder}: {len(temp_files)} frames")

with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("Updated frame_manifest.json successfully!")
