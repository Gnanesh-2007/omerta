import os
import json
import sqlite3
import pandas as pd
from collections import Counter

# ============================================================
# OMERTA - MOVEMENT INTELLIGENCE & ANALYTICS ENGINE (PHASE 5)
# Deep Spatio-Temporal Analytics, Re-ID Validation & Statistics
# ============================================================

DB_PATH = "omerta_surveillance.db"
SUMMARY_CSV = "vehicle_journey_summary.csv"
TIMELINE_CSV = "vehicle_camera_timeline.csv"
JOURNEYS_JSON = "vehicle_journeys.json"


def compute_surveillance_analytics():
    if not os.path.exists(DB_PATH) or not os.path.exists(JOURNEYS_JSON):
        print("Error: Database or Journeys JSON not found. Run 'omerta_database.py' first.")
        return

    conn = sqlite3.connect(DB_PATH)
    df_vehicles = pd.read_sql_query("SELECT * FROM vehicles", conn)
    df_stays = pd.read_sql_query("SELECT * FROM camera_stays", conn)
    df_trans = pd.read_sql_query("SELECT * FROM transitions", conn)
    conn.close()

    with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    print("=" * 80)
    print("OMERTA - SURVEILLANCE INTELLIGENCE & TRAFFIC ANALYTICS REPORT")
    print("=" * 80)

    # 1. VEHICLE STATISTICS
    total_vehicles = len(df_vehicles)
    avg_cameras = df_vehicles["total_cameras"].mean()
    max_cameras = df_vehicles["total_cameras"].max()
    min_cameras = df_vehicles["total_cameras"].min()
    avg_duration = df_vehicles["total_duration_s"].mean()

    longest_v = df_vehicles.loc[df_vehicles["total_cameras"].idxmax()]
    longest_dur_v = df_vehicles.loc[df_vehicles["total_duration_s"].idxmax()]

    print("\n[1] VEHICLE MOVEMENT STATISTICS")
    print("-" * 80)
    print(f"Total Unique Vehicles Tracked:      {total_vehicles}")
    print(f"Total Surveillance Cameras:         {df_stays['camera_key'].nunique()}")
    print(f"Average Cameras Visited / Vehicle:  {avg_cameras:.2f} cameras")
    print(f"Average Journey Duration:           {avg_duration:.2f} seconds")
    print(f"Longest Route by Camera Count:      Vehicle #{longest_v['vehicle_id']} ({longest_v['total_cameras']} cameras in {longest_v['total_duration_s']}s)")
    print(f"Longest Route by Duration:          Vehicle #{longest_dur_v['vehicle_id']} ({longest_dur_v['total_duration_s']}s across {longest_dur_v['total_cameras']} cameras)")
    print(f"Shortest Multi-Camera Journey:      {min_cameras} cameras")

    # 2. VISUAL RE-ID CONFIDENCE ANALYSIS
    confs = [j.get("reid_confidence") for j in journeys.values() if j.get("reid_confidence") is not None]
    labels = Counter([j.get("reid_label", "NO_DATA") for j in journeys.values()])

    print("\n[2] VISUAL RE-IDENTIFICATION (Re-ID) CONFIDENCE VALIDATION")
    print("-" * 80)
    if confs:
        avg_conf = sum(confs) / len(confs)
        print(f"Average Appearance Similarity:     {avg_conf * 100:.2f}%")
        print(f"High-Confidence Cross-Cam Links:    {labels.get('HIGH', 0):>3} vehicles (>= 90%)")
        print(f"Medium-Confidence Verified Links:   {labels.get('MEDIUM', 0):>3} vehicles (70% - 89%)")
        print(f"Low-Confidence (Review Flagged):    {labels.get('LOW', 0):>3} vehicles (< 70%)")
    else:
        print("Run 'reid_matcher.py' to populate Re-ID confidence analytics.")

    # 3. CAMERA TRAFFIC STATISTICS
    print("\n[3] CAMERA TRAFFIC & LOAD DISTRIBUTION")
    print("-" * 80)
    cam_counts = df_stays["camera_key"].value_counts()
    
    print("Top 5 Most Visited Cameras:")
    for rank, (cam, count) in enumerate(cam_counts.head(5).items(), 1):
        pct = (count / total_vehicles) * 100
        print(f"  {rank}. {cam:<14} : {count:>3} vehicle visits ({pct:.1f}% of total traffic)")

    print("\nLeast Visited Cameras (Perimeter / Exits):")
    for rank, (cam, count) in enumerate(cam_counts.tail(5).items(), 1):
        print(f"  {rank}. {cam:<14} : {count:>3} vehicle visits")

    # 4. ROUTE TRANSITION STATISTICS
    print("\n[4] MOST COMMON INTER-CAMERA TRANSITIONS (TRAFFIC CORRIDORS)")
    print("-" * 80)
    if not df_trans.empty:
        df_trans["pair"] = df_trans["from_camera"] + " -> " + df_trans["to_camera"]
        trans_counts = df_trans["pair"].value_counts()

        for rank, (pair, count) in enumerate(trans_counts.head(10).items(), 1):
            avg_trans_t = df_trans[df_trans["pair"] == pair]["transition_time_s"].mean()
            print(f"  {rank:>2}. {pair:<30} : {count:>3} vehicles (Avg Transition Latency: {avg_trans_t:.1f}s)")

    # 5. DIRECTIONAL MOVEMENT ANALYSIS
    print("\n[5] HEADING & DIRECTIONAL DISTRIBUTION")
    print("-" * 80)
    dir_counts = df_stays["direction"].value_counts()
    for direc, count in dir_counts.items():
        pct = (count / len(df_stays)) * 100
        print(f"  Heading {direc:<10} : {count:>4} detections ({pct:.1f}%)")

    # 6. FLEET PROFILE DISTRIBUTION
    print("\n[6] FLEET VISUAL PROFILE DISTRIBUTION")
    print("-" * 80)
    type_counts = df_vehicles["vehicle_type"].value_counts()
    for vtype, count in type_counts.items():
        print(f"  Type: {vtype:<18} : {count:>3} vehicles ({count/total_vehicles*100:.1f}%)")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    compute_surveillance_analytics()
