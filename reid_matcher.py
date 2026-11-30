import os
import json
import sqlite3
import numpy as np
from itertools import combinations

# ---------------------------------------------------------------
# reid_matcher.py  (v2 - Validation-based approach)
# ---------------------------------------------------------------
# Instead of re-clustering from scratch, this script:
#   1. Takes the existing ground-truth vehicle IDs
#   2. For each vehicle, computes pairwise cosine similarity
#      between its cross-camera observations
#   3. Assigns a confidence score = mean pairwise similarity
#   4. Flags low-confidence vehicles for manual review
#   5. Writes an enhanced vehicle_journeys.json with confidence
# ---------------------------------------------------------------

DB_PATH = os.path.join(os.getcwd(), "omerta_surveillance.db")
JOURNEYS_IN  = os.path.join(os.getcwd(), "vehicle_journeys.json")
JOURNEYS_OUT = os.path.join(os.getcwd(), "vehicle_journeys.json")  # overwrite with enhanced version
LOW_CONF_CSV = os.path.join(os.getcwd(), "low_confidence_matches.csv")


def get_embeddings_by_vehicle(conn):
    """Get all embeddings grouped by original vehicle_id."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT vehicle_id, camera_key, start_time_s, end_time_s,
               image_path, embedding
        FROM vehicle_observations
        WHERE embedding IS NOT NULL
        ORDER BY vehicle_id, start_time_s
        """
    )
    rows = cur.fetchall()

    vehicles = {}
    for r in rows:
        vid = r[0]
        emb = np.frombuffer(r[5], dtype=np.float32) if r[5] else None
        if emb is None:
            continue
        if vid not in vehicles:
            vehicles[vid] = []
        vehicles[vid].append({
            "camera_key": r[1],
            "start": float(r[2]),
            "end": float(r[3]),
            "image_path": r[4],
            "embedding": emb,
        })
    return vehicles


def compute_vehicle_confidence(obs_list):
    """
    Compute Re-ID confidence for a single vehicle.
    
    For each pair of observations from DIFFERENT cameras,
    compute cosine similarity. The vehicle's confidence is
    the mean of these cross-camera similarities.
    
    Returns: (confidence_score, per_pair_details)
    """
    if len(obs_list) < 2:
        return 1.0, []  # single observation = no cross-camera check needed

    # Get unique camera observations (use first obs per camera)
    by_camera = {}
    for obs in obs_list:
        cam = obs["camera_key"]
        if cam not in by_camera:
            by_camera[cam] = obs

    if len(by_camera) < 2:
        return 1.0, []  # only one camera

    cam_obs = list(by_camera.values())
    
    sims = []
    pair_details = []
    for i in range(len(cam_obs)):
        for j in range(i + 1, len(cam_obs)):
            a = cam_obs[i]["embedding"]
            b = cam_obs[j]["embedding"]
            sim = float(np.dot(a, b))
            sims.append(sim)
            pair_details.append({
                "cam_a": cam_obs[i]["camera_key"],
                "cam_b": cam_obs[j]["camera_key"],
                "similarity": round(sim, 4),
            })

    confidence = float(np.mean(sims)) if sims else 1.0
    return round(confidence, 4), pair_details


def confidence_label(score):
    if score >= 0.90:
        return "HIGH"
    elif score >= 0.70:
        return "MEDIUM"
    else:
        return "LOW"


def main():
    if not os.path.exists(JOURNEYS_IN):
        print("vehicle_journeys.json not found. Run omerta_database.py first.")
        return

    with open(JOURNEYS_IN, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    conn = sqlite3.connect(DB_PATH)
    veh_embeddings = get_embeddings_by_vehicle(conn)
    conn.close()

    print("=" * 70)
    print("OMERTA Re-ID VALIDATION ENGINE")
    print("=" * 70)

    low_conf_rows = []
    stats = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NO_DATA": 0}

    for vid, jdata in journeys.items():
        vid_int = int(vid)
        obs_list = veh_embeddings.get(vid_int, [])

        if not obs_list or len(obs_list) < 2:
            jdata["reid_confidence"] = None
            jdata["reid_label"] = "NO_DATA"
            stats["NO_DATA"] += 1
            continue

        confidence, pairs = compute_vehicle_confidence(obs_list)
        label = confidence_label(confidence)

        jdata["reid_confidence"] = confidence
        jdata["reid_label"] = label

        # Add per-step confidence (similarity to the vehicle's mean embedding)
        mean_emb = np.mean([o["embedding"] for o in obs_list], axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm

        for step in jdata.get("timeline", []):
            # Find matching observation
            cam = step["camera_key"]
            matched = [o for o in obs_list if o["camera_key"] == cam]
            if matched:
                step_sim = float(np.dot(matched[0]["embedding"], mean_emb))
                step["confidence"] = round(step_sim, 4)
            else:
                step["confidence"] = None

        stats[label] += 1

        if label == "LOW":
            # Find the worst pair
            worst = min(pairs, key=lambda p: p["similarity"]) if pairs else None
            low_conf_rows.append({
                "vehicle_id": vid,
                "confidence": confidence,
                "total_cameras": jdata.get("total_cameras", 0),
                "worst_pair": f"{worst['cam_a']} vs {worst['cam_b']}" if worst else "",
                "worst_sim": worst["similarity"] if worst else "",
            })

        print(f"  Vehicle #{vid:>4s}  |  Cameras: {jdata.get('total_cameras', '?'):>2}  |  "
              f"Re-ID Confidence: {confidence:.4f}  [{label}]")

    # Save enhanced journeys
    with open(JOURNEYS_OUT, "w", encoding="utf-8") as f:
        json.dump(journeys, f, indent=2)

    # Save low-confidence CSV
    if low_conf_rows:
        import csv
        with open(LOW_CONF_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["vehicle_id", "confidence",
                                               "total_cameras", "worst_pair", "worst_sim"])
            w.writeheader()
            w.writerows(low_conf_rows)

    print()
    print("=" * 70)
    print("Re-ID VALIDATION SUMMARY")
    print("=" * 70)
    print(f"  HIGH confidence (>= 0.90):   {stats['HIGH']:>3} vehicles")
    print(f"  MEDIUM confidence (0.70-0.89): {stats['MEDIUM']:>3} vehicles")
    print(f"  LOW confidence (< 0.70):     {stats['LOW']:>3} vehicles")
    print(f"  No embedding data:           {stats['NO_DATA']:>3} vehicles")
    print(f"  Total vehicles:              {sum(stats.values()):>3}")
    print()
    if low_conf_rows:
        print(f"  Low-confidence report: {LOW_CONF_CSV}")
    print(f"  Enhanced journeys:     {JOURNEYS_OUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
