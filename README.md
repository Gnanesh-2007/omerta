# 🛰️ OMERTA — Cross-Camera Vehicle Tracking & Journey History System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)](https://opencv.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
![Multi-Camera ReID](https://img.shields.io/badge/Multi--Camera-Vehicle%20Tracking-orange.svg)

---

## 📌 Executive Overview

**Omerta** is an automated multi-camera surveillance intelligence system designed to track vehicles across overlapping and non-overlapping camera networks (CityFlow / AI City Challenge) and reconstruct their complete **cross-camera movement history and journey routes**.

Instead of relying on fragile low-resolution license plate OCR, Omerta reconstructs comprehensive **vehicle surveillance dossiers** by performing spatio-temporal tracking, inter-camera journey linking, visual attribute recognition (color & vehicle classification), dwell-time analytics, and route timeline synthesis.

![Camera Transition Network](camera_transition_network.png)

---

## 🔄 System Pipeline Architecture

```
                       Input Multi-Camera Streams
                       (S01, S03, S04 - 36 Cameras)
                                   │
                                   ▼
                   Multi-Camera Frame Extraction
                     (extract_multicamera_frames.py)
                                   │
                                   ▼
                     Vehicle Tracking & Association
                      (cross_camera_tracking.py)
                                   │
                                   ▼
                    Spatio-Temporal Trajectory Linking
                     (Chronological Journey Milestones)
                                   │
                                   ▼
                    Visual Attribute Extraction
                 (HSV Color Profiling + Vehicle Type)
                                   │
                                   ▼
                 Dossier Synthesis & Route Mapping
                 (Dwell Times, Timestamps, Directions)
                                   │
                                   ▼
                   Structured Outputs & Visual Dashboard
        (vehicle_journey_summary.csv, timeline CSV, JSON, HTML)
```

---

## ✨ Flagship Capabilities

### 1. Cross-Camera Journey & Route Reconstruction
- Reconstructs complete multi-camera paths across the surveillance grid (e.g. `S01/c004 ➔ S01/c003 ➔ S01/c005 ➔ S01/c002 ➔ S01/c001`).
- Tracks vehicles across up to **24 distinct surveillance cameras**.

### 2. Dwell Time & Inter-Camera Transition Analytics
- Computes exact entry and exit timestamps (e.g., `T+6.1s to T+13.6s`) and duration spent in each camera's field of view.
- Evaluates travel transitions between camera intersections.

### 3. Motion Dynamics & Direction Analysis
- Calculates vehicle trajectory vectors to determine heading (`East-to-West`, `North-to-South`, `West-to-East`, `South-to-North`).

### 4. Vehicle Visual Profiling
- Detects dominant vehicle color using HSV color quantization (White, Black, Silver/Gray, Red, Blue, etc.).
- Estimates vehicle type (Sedan/Hatchback, SUV/Van, Truck/Bus).

### 5. Interactive Visual Dashboard & CLI Inspection
- **CLI Inspector** (`inspect_journey.py`): Instant ASCII route maps and dossier timelines.
- **HTML Dashboard** (`omerta_journey_dashboard.html`): Self-contained visual report with embedded multi-camera surveillance crops.

---

## 🚀 Quick Start Guide

### 1. Reconstruct All Vehicle Journeys
```powershell
python cross_camera_tracking.py
# or using master pipeline CLI:
python omerta_pipeline.py --stage track
```

### 2. Inspect a Vehicle Dossier (CLI)
```powershell
python inspect_journey.py 7
python inspect_journey.py 260
```

### 3. Generate and Open the Visual HTML Dashboard
```powershell
python generate_journey_dashboard.py
Start-Process .\omerta_journey_dashboard.html
```

---

## 🌐 Web Server & Interactive Dashboards

### FastAPI REST API & Network Dashboard
Start the production web server to browse the interactive network dashboard (`/`) and query vehicle dossiers:

```powershell
uvicorn server:app --host 0.0.0.0 --port 8000
```

- **Dashboard UI:** `http://localhost:8000/`
- **Interactive API Docs:** `http://localhost:8000/docs`
- **REST Endpoints:**
  - `GET /api/status` — System health check and indexed vehicle count
  - `GET /api/vehicles` — List tracked vehicles (filterable by `query`, `min_cameras`, `reid_label`)
  - `GET /api/vehicles/{id}` — Full multi-camera dossier and timeline for a vehicle
  - `GET /api/analytics` — Fleet metrics, top cameras, corridor transitions, and Re-ID confidence summary
  - `GET /api/provenance` — Pipeline provenance audit manifest

### Streamlit Analytics App
```powershell
streamlit run app_streamlit.py
```

---

## 📦 Media & Release Assets

Raw cropped frames (`multicamera_vehicle_crops/`, `best_plate_crops/`, `vehicle_crops/`, `annotated_frames/`), heavy standalone HTML reports (`omerta_journey_dashboard.html`, `omerta_visual_report.html`), and rendered H.264 tracking videos (`web_videos/*.mp4`) are excluded from Git to keep the repository lightweight.

The prebuilt SQLite database (`omerta_surveillance.db`), JSON journey indices (`vehicle_journeys.json`, `vehicle_journeys_reid.json`), and interactive network dashboard (`omerta_network_dashboard.html`) are included so the FastAPI server and Streamlit app run out of the box. Rendered H.264 tracking videos can be downloaded from **GitHub Releases** (extract into `web_videos/` if you want local video playback in the dashboard).

---

## 📊 Output Data Specification

### 1. `vehicle_journey_summary.csv`
| Field | Description |
|---|---|
| `Vehicle_ID` | Identifier of the vehicle |
| `Total_Cameras` | Number of distinct cameras traversed |
| `Route` | Chronological camera sequence (e.g. `c004 -> c003 -> c001`) |
| `Start_Camera` | First camera to capture the vehicle |
| `End_Camera` | Last camera to capture the vehicle |
| `First_Seen_Time_s` | Initial entry timestamp in seconds |
| `Last_Seen_Time_s` | Final exit timestamp in seconds |
| `Total_Duration_s` | Overall journey duration across the network |
| `Vehicle_Color` | Detected dominant color |
| `Vehicle_Type` | Estimated vehicle classification |

### 2. `vehicle_camera_timeline.csv`
Timestamped step-by-step log of every camera stay per vehicle with dwell times, frames, and heading directions.

### 3. `vehicle_journeys.json`
Hierarchical JSON data suitable for REST APIs, dashboard backends, and geographic information systems.

---

## 🔍 PowerShell Inspection Recipes

View vehicles with the longest multi-camera journeys:
```powershell
Import-Csv .\vehicle_journey_summary.csv |
Sort-Object {[int]$_.Total_Cameras} -Descending |
Select-Object -First 25 Vehicle_ID,Total_Cameras,Total_Duration_s,Vehicle_Color,Route
```

Filter vehicles by color:
```powershell
Import-Csv .\vehicle_journey_summary.csv |
Where-Object {$_.Vehicle_Color -eq "Blue"} |
Select-Object Vehicle_ID,Total_Cameras,Route
```
