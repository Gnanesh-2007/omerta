import os
import sys
import json
import argparse
import pandas as pd

# ============================================================
# OMERTA - SURVEILLANCE INTELLIGENCE QUERY ENGINE
# Search and filter cross-camera vehicle journeys
# ============================================================

SUMMARY_CSV = "vehicle_journey_summary.csv"
TIMELINE_CSV = "vehicle_camera_timeline.csv"
JOURNEYS_JSON = "vehicle_journeys.json"


def load_data():
    if not os.path.exists(SUMMARY_CSV) or not os.path.exists(TIMELINE_CSV):
        print("Error: Dataset CSVs not found. Run 'cross_camera_tracking.py' first.")
        sys.exit(1)
    df_sum = pd.read_csv(SUMMARY_CSV)
    df_time = pd.read_csv(TIMELINE_CSV)
    return df_sum, df_time


def query_surveillance(args):
    df_sum, df_time = load_data()
    filtered_df = df_sum.copy()

    # Filter by Camera
    if args.camera:
        cam_query = args.camera.lower()
        filtered_df = filtered_df[filtered_df["Route"].str.lower().str.contains(cam_query)]

    # Filter by Color
    if args.color:
        filtered_df = filtered_df[filtered_df["Vehicle_Color"].str.lower() == args.color.lower()]

    # Filter by Vehicle Type
    if args.type:
        filtered_df = filtered_df[filtered_df["Vehicle_Type"].str.lower().str.contains(args.type.lower())]

    # Filter by Minimum Cameras Visited
    if args.min_cameras:
        filtered_df = filtered_df[filtered_df["Total_Cameras"] >= args.min_cameras]

    # Filter by Time Range
    if args.time:
        t_start, t_end = args.time
        filtered_df = filtered_df[
            (filtered_df["First_Seen_Time_s"] <= t_end) & 
            (filtered_df["Last_Seen_Time_s"] >= t_start)
        ]

    print("=" * 80)
    print(f"OMERTA SURVEILLANCE INTELLIGENCE QUERY RESULTS ({len(filtered_df)} matches)")
    print("=" * 80)

    if filtered_df.empty:
        print("No vehicles matched the search criteria.")
    else:
        display_cols = ["Vehicle_ID", "Total_Cameras", "Vehicle_Color", "Vehicle_Type", "Total_Duration_s", "Route"]
        print(filtered_df[display_cols].head(25).to_string(index=False))

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Omerta Surveillance Search & Query Engine")
    parser.add_argument("--camera", type=str, help="Search for vehicles that traversed a specific camera (e.g. 'c001')")
    parser.add_argument("--color", type=str, help="Filter by vehicle color (e.g. 'Blue', 'White', 'Black')")
    parser.add_argument("--type", type=str, help="Filter by vehicle type (e.g. 'SUV', 'Sedan', 'Truck')")
    parser.add_argument("--min-cameras", type=int, default=2, help="Minimum number of cameras visited")
    parser.add_argument("--time", type=float, nargs=2, metavar=("START", "END"), help="Time interval in seconds (e.g. '--time 5.0 20.0')")

    args = parser.parse_args()
    query_surveillance(args)


if __name__ == "__main__":
    main()
