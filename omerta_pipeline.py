#!/usr/bin/env python
"""
================================================================================
OMERTA --- Multi-Camera Vehicle Tracking & Journey History System
================================================================================
Master Orchestrator CLI for cross-camera tracking, trajectory analytics, and journey reconstruction.
"""

import os
import sys
import argparse
import subprocess
import time
import pandas as pd


def print_banner():
    print(r"""
================================================================================
  ___  __  __ _____ ____ _____  _    
 / _ \|  \/  | ____|  _ \_   _|/ \   
| | | | |\/| |  _| | |_) || | / _ \  
| |_| | |  | | |___|  _ < | |/ ___ \ 
 \___/|_|  |_|_____|_| \_\|_/_/   \_\
 Multi-Camera Vehicle Tracking & Journey History System
================================================================================
""")


def run_stage(stage_name, script_name, description):
    print(f"\n[STAGE: {stage_name.upper()}] ---> {description}")
    print(f"Executing: python {script_name}")
    start_time = time.time()
    
    cmd = [sys.executable, script_name]
    ret = subprocess.run(cmd, cwd=os.getcwd())
    
    elapsed = time.time() - start_time
    if ret.returncode != 0:
        print(f"\n[ERROR] Stage '{stage_name}' failed with exit code {ret.returncode}")
        return False
    else:
        print(f"[SUCCESS] Stage '{stage_name}' completed in {elapsed:.2f}s")
        return True


def display_journey_summary():
    summary_csv = os.path.join(os.getcwd(), "vehicle_journey_summary.csv")
    if not os.path.exists(summary_csv):
        print(f"Summary file not found: {summary_csv}")
        return

    try:
        df = pd.read_csv(summary_csv)
        print("\n" + "=" * 80)
        print("OMERTA - CROSS-CAMERA VEHICLE TRACKING & JOURNEY RECONSTRUCTION")
        print("=" * 80)
        
        df_sorted = df.sort_values(by="Total_Cameras", ascending=False).reset_index(drop=True)
        print(df_sorted.head(25).to_string(index=False))
        print("=" * 80)
        print(f"Total Unique Vehicles Tracked: {len(df)}")
        multi_cam = len(df[df["Total_Cameras"] > 1])
        print(f"Multi-Camera Vehicles (>1 camera): {multi_cam} ({multi_cam/len(df)*100:.1f}%)")
        print("=" * 80 + "\n")
    except Exception as e:
        print(f"Could not load summary: {e}")


def main():
    print_banner()
    
    parser = argparse.ArgumentParser(description="Omerta Vehicle Tracking & Journey Pipeline Runner")
    parser.add_argument(
        "--stage",
        choices=["all", "extract", "track", "dashboard", "summary"],
        default="track",
        help="Pipeline stage to execute. Default: 'track'"
    )

    args = parser.parse_args()

    stages = {
        "extract": ("extract_multicamera_frames.py", "Extract vehicle crops from multi-camera video streams"),
        "track": ("cross_camera_tracking.py", "Cross-camera trajectory tracking & vehicle journey reconstruction"),
        "dashboard": ("generate_journey_dashboard.py", "Generate interactive visual journey HTML dashboard"),
    }

    if args.stage == "all":
        order = ["extract", "track", "dashboard"]
        for stg in order:
            script, desc = stages[stg]
            if os.path.exists(script):
                success = run_stage(stg, script, desc)
                if not success:
                    sys.exit(1)
            else:
                print(f"[SKIP] Script {script} not found for stage {stg}")
        display_journey_summary()

    elif args.stage == "summary":
        display_journey_summary()

    else:
        script, desc = stages[args.stage]
        if os.path.exists(script):
            success = run_stage(args.stage, script, desc)
            if success and args.stage == "track":
                display_journey_summary()
        else:
            print(f"[ERROR] Script {script} not found for stage {args.stage}")
            sys.exit(1)


if __name__ == "__main__":
    main()
