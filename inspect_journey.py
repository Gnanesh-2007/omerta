import os
import sys
import json
import pandas as pd

# ============================================================
# OMERTA - INTERACTIVE VEHICLE JOURNEY INSPECTOR
# Query and visualize cross-camera vehicle journey dossiers
# ============================================================

SUMMARY_CSV = "vehicle_journey_summary.csv"
TIMELINE_CSV = "vehicle_camera_timeline.csv"
JOURNEYS_JSON = "vehicle_journeys.json"


def inspect_vehicle_journey(vehicle_id_query):
    if not os.path.exists(JOURNEYS_JSON):
        print("Error: Journey data not found. Run 'cross_camera_tracking.py' first.")
        return

    with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    v_key = str(vehicle_id_query).strip()
    if v_key not in journeys:
        print(f"Vehicle ID '{vehicle_id_query}' not found.")
        print(f"Available IDs: {list(journeys.keys())[:25]}...")
        return

    data = journeys[v_key]

    print("=" * 80)
    print(f"OMERTA SURVEILLANCE DOSSIER — VEHICLE ID #{data['vehicle_id']}")
    print("=" * 80)
    print(f"Vehicle Profile:        {data['vehicle_color']} {data['vehicle_type']}")
    print(f"Total Cameras Visited:  {data['total_cameras']} cameras")
    print(f"Journey Start Time:     T+{data['first_seen_time_s']}s (Frame #{data['first_seen_frame']})")
    print(f"Journey End Time:       T+{data['last_seen_time_s']}s (Frame #{data['last_seen_frame']})")
    print(f"Total Journey Duration: {data['total_journey_duration_s']} seconds")
    print("-" * 80)
    print(f"COMPLETE RECONSTRUCTED ROUTE:")
    print(f"  {data['route']}")
    print("-" * 80)

    print("STEP-BY-STEP CAMERA TIMELINE & MANEUVERS:")
    print("-" * 80)
    print(f"{'Step':<5} | {'Camera FOV':<12} | {'Time Range':<16} | {'Dwell Time':<10} | {'Heading Direction'}")
    print("-" * 80)

    for idx, step in enumerate(data["timeline"], 1):
        cam = step["camera_key"]
        t_range = f"{step['entry_time_s']}s - {step['exit_time_s']}s"
        dwell = f"{step['dwell_time_s']}s"
        heading = step["direction"]
        print(f"#{idx:<4} | {cam:<12} | {t_range:<16} | {dwell:<10} | {heading}")

    print("=" * 80)
    print("ASCII ROUTE GRAPH:")
    route_boxes = [f"[{s['camera_key']} ({s['dwell_time_s']}s)]" for s in data["timeline"]]
    print("  " + "  ===>  ".join(route_boxes))
    print("=" * 80)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        target = "7"
    inspect_vehicle_journey(target)
