import os
import json
import sqlite3
import torch
import torchvision.transforms as T
from torchvision import models
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------
# reid_feature_extractor.py
# ---------------------------------------------------------------
# This script extracts a visual embedding for every vehicle observation
# (camera stay) using a pretrained ResNet‑50 backbone. The embedding is
# stored in the SQLite table `vehicle_observations` as a BLOB.
# ---------------------------------------------------------------

DB_PATH = os.path.join(os.getcwd(), "omerta_surveillance.db")
JOURNEYS_JSON = os.path.join(os.getcwd(), "vehicle_journeys.json")

# -------------------------------------------------------------------
# Helper: ensure schema exists
# -------------------------------------------------------------------

def ensure_schema(conn: sqlite3.Connection):
    cur = conn.cursor()
    # create observations table if missing
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS vehicle_observations (
            obs_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id   INTEGER NOT NULL,
            camera_key   TEXT NOT NULL,
            start_time_s REAL NOT NULL,
            end_time_s   REAL NOT NULL,
            duration_s   REAL NOT NULL,
            direction    TEXT,
            image_path   TEXT,
            embedding    BLOB,
            confidence   REAL
        )
        """
    )
    # add columns to vehicles for final Re‑ID groups
    cur.execute("PRAGMA table_info(vehicles)")
    cols = [row[1] for row in cur.fetchall()]
    if "reid_group_id" not in cols:
        cur.execute("ALTER TABLE vehicles ADD COLUMN reid_group_id INTEGER")
    if "reid_confidence" not in cols:
        cur.execute("ALTER TABLE vehicles ADD COLUMN reid_confidence REAL")
    conn.commit()

# -------------------------------------------------------------------
# Load pretrained model (ResNet‑50, remove final FC layer)
# -------------------------------------------------------------------

def get_model():
    model = models.resnet50(pretrained=True)
    # discard the final linear classification layer
    modules = list(model.children())[:-1]  # all layers except the last FC
    model = torch.nn.Sequential(*modules)
    model.eval()
    return model

# -------------------------------------------------------------------
# Transform for image preprocessing (ImageNet normalization)
# -------------------------------------------------------------------
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# -------------------------------------------------------------------
# Main extraction routine
# -------------------------------------------------------------------
def extract_embeddings():
    if not os.path.exists(JOURNEYS_JSON):
        print("Journeys JSON not found – run the previous pipeline first.")
        return

    with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    conn = sqlite3.connect(DB_PATH)
    ensure_schema(conn)
    cur = conn.cursor()
    model = get_model()

    for veh_id, veh_data in tqdm(journeys.items(), desc="Vehicles"):
        timeline = veh_data.get("timeline", [])
        for step in timeline:
            img_path = step.get("image_path")
            if not img_path or not os.path.exists(img_path):
                # skip if no image
                continue
            # Load image and compute embedding
            from PIL import Image
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0)  # shape (1,3,224,224)
            with torch.no_grad():
                emb = model(tensor)  # shape (1,2048,1,1)
                emb = emb.squeeze().cpu().numpy()  # (2048,)
                # Normalise to unit length for cosine similarity later
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                emb_blob = emb.astype(np.float32).tobytes()

            # Insert observation record
            cur.execute(
                """
                INSERT INTO vehicle_observations (
                    vehicle_id, camera_key, start_time_s, end_time_s,
                    duration_s, direction, image_path, embedding, confidence
                ) VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (
                    int(veh_id),
                    step.get("camera_key"),
                    float(step.get("start_time_s")),
                    float(step.get("end_time_s")),
                    float(step.get("duration_s")),
                    step.get("direction"),
                    img_path,
                    emb_blob,
                    None,  # confidence to be filled after matching
                ),
            )
    conn.commit()
    conn.close()
    print("[OK] Feature extraction completed and observations stored.")

if __name__ == "__main__":
    extract_embeddings()
