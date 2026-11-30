import os
import sys
import json
import sqlite3
import argparse
import pandas as pd

# ============================================================
# OMERTA - INTELLIGENT SURVEILLANCE SEARCH ENGINE (PHASE 3)
# Search by Vehicle ID, Camera, Route Transition, or Attributes
# ============================================================

DB_PATH = "omerta_surveillance.db"
JOURNEYS_JSON = "vehicle_journeys.json"
JOURNEY_DB_CSV = "vehicle_journey_database.csv"


def search_by_vehicle_id(vehicle_id):
    if not os.path.exists(JOURNEYS_JSON):
        print("Error: Journey data not found. Run 'omerta_database.py' first.")
        return

    with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    v_str = str(vehicle_id).strip()
    if v_str not in journeys:
        print(f"\n[!] Vehicle ID #{vehicle_id} not found in database.")
        print(f"Sample available IDs: {list(journeys.keys())[:20]}...")
        return

    j = journeys[v_str]
    conf_str = f"{j['reid_confidence']*100:.1f}% [{j.get('reid_label', 'N/A')}]" if j.get("reid_confidence") else "N/A"

    print("\n" + "=" * 80)
    print(f"SEARCH RESULT: DOSSIER FOR VEHICLE #{j['vehicle_id']}")
    print("=" * 80)
    print(f"Vehicle Classification:  {j['vehicle_color']} {j['vehicle_type']}")
    print(f"Visual Re-ID Confidence: {conf_str}")
    print(f"Total Cameras Visited:   {j['total_cameras']} cameras")
    print(f"Total Journey Duration:  {j['total_journey_duration_s']} seconds (T+{j['first_seen_time_s']}s -> T+{j['last_seen_time_s']}s)")
    print("-" * 80)
    print(f"COMPLETE RECONSTRUCTED ROUTE:")
    print(f"  {j['route']}")
    print("-" * 80)
    print(f"{'Step':<5} | {'Camera FOV':<14} | {'Start Time':<10} | {'End Time':<10} | {'Duration':<10} | {'Direction':<10} | {'Re-ID':<8} | {'Image Crop'}")
    print("-" * 80)

    for idx, s in enumerate(j["timeline"], 1):
        img_tag = "[Available]" if s.get("image_path") else "[No Crop]"
        step_c = f"{s['confidence']*100:.0f}%" if s.get("confidence") else "-"
        print(f"#{idx:<4} | {s['camera_key']:<14} | {s['start_time_s']:<9}s | {s['end_time_s']:<9}s | {s['duration_s']:<9}s | {s['direction']:<10} | {step_c:<8} | {img_tag}")

    print("=" * 80)


def search_by_camera(camera_query):
    if not os.path.exists(DB_PATH):
        print("Error: SQLite database not found. Run 'omerta_database.py' first.")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cam_clean = f"%{camera_query.strip()}%"
    cursor.execute("""
    SELECT DISTINCT v.vehicle_id, v.vehicle_color, v.vehicle_type, cs.start_time_s, cs.end_time_s, cs.duration_s, cs.direction, v.total_cameras, v.route
    FROM camera_stays cs
    JOIN vehicles v ON cs.vehicle_id = v.vehicle_id
    WHERE cs.camera_key LIKE ? OR cs.camera LIKE ?
    ORDER BY cs.start_time_s ASC
    """, (cam_clean, cam_clean))

    rows = cursor.fetchall()
    conn.close()

    print("\n" + "=" * 80)
    print(f"SEARCH RESULT: VEHICLES DETECTED AT CAMERA '{camera_query.upper()}' ({len(rows)} vehicles)")
    print("=" * 80)

    if not rows:
        print("No vehicles recorded at this camera.")
    else:
        print(f"{'Vehicle ID':<12} | {'Profile':<22} | {'Time Range':<16} | {'Dwell Time':<10} | {'Direction':<10} | {'Total Cams'}")
        print("-" * 80)
        for r in rows:
            v_id, color, v_type, t_in, t_out, dur, direc, tot_cams, route = r
            profile = f"{color} {v_type}"
            t_range = f"T+{t_in}s - T+{t_out}s"
            print(f"#{v_id:<11} | {profile:<22} | {t_range:<16} | {dur:<9}s | {direc:<10} | {tot_cams}")

    print("=" * 80)


def search_by_route(from_cam, to_cam=None):
    if not os.path.exists(DB_PATH):
        print("Error: SQLite database not found. Run 'omerta_database.py' first.")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if to_cam:
        cursor.execute("""
        SELECT DISTINCT v.vehicle_id, v.vehicle_color, v.vehicle_type, v.route, v.total_cameras, v.total_duration_s
        FROM transitions t
        JOIN vehicles v ON t.vehicle_id = v.vehicle_id
        WHERE (t.from_camera LIKE ? OR t.from_camera LIKE ?)
          AND (t.to_camera LIKE ? OR t.to_camera LIKE ?)
        """, (f"%{from_cam}%", f"%{from_cam}%", f"%{to_cam}%", f"%{to_cam}%"))
        route_desc = f"{from_cam} -> {to_cam}"
    else:
        cursor.execute("""
        SELECT DISTINCT v.vehicle_id, v.vehicle_color, v.vehicle_type, v.route, v.total_cameras, v.total_duration_s
        FROM vehicles v
        WHERE v.route LIKE ?
        """, (f"%{from_cam}%",))
        route_desc = from_cam

    rows = cursor.fetchall()
    conn.close()

    print("\n" + "=" * 80)
    print(f"SEARCH RESULT: VEHICLES FOLLOWING ROUTE '{route_desc}' ({len(rows)} matches)")
    print("=" * 80)

    if not rows:
        print("No vehicles found for this corridor transition.")
    else:
        for r in rows:
            v_id, color, v_type, route, tot_cams, dur = r
            print(f"Vehicle #{v_id:<5} ({color} {v_type}) | Route: {route}")

    print("=" * 80)


def interactive_menu():
    print("\n" + "=" * 80)
    print("OMERTA INTELLIGENT SURVEILLANCE INVESTIGATION CONSOLE")
    print("=" * 80)
    while True:
        print("\n[1] Search by Vehicle ID (e.g. 263)")
        print("[2] Search by Camera (e.g. S04/c019)")
        print("[3] Search by Route Corridor (e.g. S04/c021 S04/c018)")
        print("[4] Exit")
        choice = input("\nEnter choice [1-4]: ").strip()

        if choice == "1":
            vid = input("Enter Vehicle ID: ").strip()
            search_by_vehicle_id(vid)
        elif choice == "2":
            cam = input("Enter Camera ID: ").strip()
            search_by_camera(cam)
        elif choice == "3":
            corridor = input("Enter Corridor (two cameras separated by space): ").strip().split()
            if len(corridor) >= 2:
                search_by_route(corridor[0], corridor[1])
            elif len(corridor) == 1:
                search_by_route(corridor[0])
            else:
                print("Invalid input.")
        elif choice == "4":
            print("Exiting search console.")
            break
        else:
            print("Invalid selection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Omerta Intelligent Vehicle Search Engine")
    parser.add_argument("--vehicle", type=str, help="Search by Vehicle ID (e.g. 263)")
    parser.add_argument("--camera", type=str, help="Search by Camera ID (e.g. S04/c019)")
    parser.add_argument("--route", nargs="+", help="Search by Route Transition (e.g. S04/c021 S04/c018)")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive search CLI")

    args = parser.parse_args()

    if args.vehicle:
        search_by_vehicle_id(args.vehicle)
    elif args.camera:
        search_by_camera(args.camera)
    elif args.route:
        if len(args.route) >= 2:
            search_by_route(args.route[0], args.route[1])
        else:
            search_by_route(args.route[0])
    elif args.interactive or len(sys.argv) == 1:
        interactive_menu()
