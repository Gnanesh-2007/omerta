import os
import re
import csv
import sys
import cv2
import pandas as pd
from collections import defaultdict

# ============================================================
# OMERTA - VEHICLE EVIDENCE INSPECTOR
# Inspect all camera evidence, crops, and OCR readings for a vehicle
# ============================================================

SUMMARY_CSV = "vehicle_plate_summary.csv"
IMAGE_CSV = "vehicle_plate_results_improved.csv"
CROPS_DIR = "best_plate_crops"
FRAMES_DIR = "best_multicamera_frames"


def inspect_vehicle(vehicle_id_query):
    if not os.path.exists(SUMMARY_CSV) or not os.path.exists(IMAGE_CSV):
        print("Error: CSV result files not found. Run the OCR pipeline first.")
        return

    df_summary = pd.read_csv(SUMMARY_CSV)
    df_images = pd.read_csv(IMAGE_CSV)

    v_id_str = str(vehicle_id_query).strip()
    df_summary["Vehicle_ID"] = df_summary["Vehicle_ID"].astype(str)
    df_images["Vehicle_ID"] = df_images["Vehicle_ID"].astype(str)

    match_sum = df_summary[df_summary["Vehicle_ID"] == v_id_str]
    if match_sum.empty:
        print(f"Vehicle ID '{vehicle_id_query}' not found in summary.")
        print(f"Available Vehicle IDs: {', '.join(df_summary['Vehicle_ID'].head(20).tolist())}...")
        return

    row = match_sum.iloc[0]
    print("=" * 75)
    print(f"OMERTA VEHICLE DOSSIER: Vehicle ID {v_id_str}")
    print("=" * 75)
    print(f"Final Plate Consensus:  {row['Final_Plate_Number']}")
    print(f"Consensus Votes:        {row['Votes']}")
    print(f"Weighted Score:         {row['Weighted_Score']}")
    print(f"Distinct Cameras:       {row['Distinct_Cameras']}")
    print(f"Total Plate Crops:      {row['Total_Crops']}")
    print(f"All Raw OCR Readings:   {row['All_OCR_Readings']}")
    print("-" * 75)

    # Detailed image observations
    img_matches = df_images[df_images["Vehicle_ID"] == v_id_str]
    print("CAMERA OBSERVATIONS & EVIDENCE:")
    print("-" * 75)
    
    for idx, (_, img_row) in enumerate(img_matches.iterrows(), 1):
        plate_str = img_row['Plate_Number'] if pd.notna(img_row['Plate_Number']) else "[NO OCR]"
        print(f"[{idx}] Camera: {img_row['Camera']} | Plate: {plate_str:<10} | Size: {img_row['Dimensions']} | File: {img_row['Image']}")
        print(f"    Source Path: {img_row['Source_Path']}")

    print("=" * 75)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        target_id = sys.argv[1]
    else:
        target_id = "26"
    inspect_vehicle(target_id)
