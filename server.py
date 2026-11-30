import os
import json
import sqlite3
from typing import Optional
from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ============================================================
# OMERTA - SURVEILLANCE & RE-ID BACKEND API SERVER
# Production Web Server with REST API & Static Asset Streaming
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_HTML = os.path.join(BASE_DIR, "omerta_network_dashboard.html")
JOURNEYS_JSON  = os.path.join(BASE_DIR, "vehicle_journeys.json")
DB_PATH        = os.path.join(BASE_DIR, "omerta_surveillance.db")
PROVENANCE_MANIFEST = os.path.join(BASE_DIR, "data", "provenance_manifest.json")
FRAMES_DIR     = os.path.join(BASE_DIR, "annotated_frames")
VIDEOS_DIR     = os.path.join(BASE_DIR, "annotated_videos")
DATA_DIR       = os.path.join(BASE_DIR, "data")
CROPS_DIR      = os.path.join(BASE_DIR, "multicamera_vehicle_crops")

app = FastAPI(
    title="OMERTA Multi-Camera Surveillance & Re-ID API",
    description="REST API and Real-Time Surveillance Intelligence Server for OMERTA MTMC Tracking",
    version="2.0.0"
)

# Enable CORS for cross-origin integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static asset folders
WEB_VIDEOS_DIR = os.path.join(BASE_DIR, "web_videos")
if os.path.isdir(WEB_VIDEOS_DIR):
    app.mount("/web_videos", StaticFiles(directory=WEB_VIDEOS_DIR), name="web_videos")
if os.path.isdir(FRAMES_DIR):
    app.mount("/annotated_frames", StaticFiles(directory=FRAMES_DIR), name="annotated_frames")
if os.path.isdir(VIDEOS_DIR):
    app.mount("/annotated_videos", StaticFiles(directory=VIDEOS_DIR), name="annotated_videos")
if os.path.isdir(CROPS_DIR):
    app.mount("/multicamera_vehicle_crops", StaticFiles(directory=CROPS_DIR), name="multicamera_vehicle_crops")
if os.path.isdir(DATA_DIR):
    app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")


def load_journeys():
    if os.path.exists(JOURNEYS_JSON):
        with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serves the main interactive OMERTA surveillance dashboard."""
    if os.path.exists(DASHBOARD_HTML):
        with open(DASHBOARD_HTML, "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>Dashboard HTML not found. Run generate_network_dashboard.py</h1>", status_code=404)


@app.get("/api/status")
async def get_system_status():
    """System health check & pipeline status."""
    journeys = load_journeys()
    return {
        "status": "ONLINE",
        "service": "OMERTA MTMC Surveillance Engine",
        "total_vehicles_indexed": len(journeys),
        "database_connected": os.path.exists(DB_PATH),
        "surveillance_streams_available": len(os.listdir(FRAMES_DIR)) if os.path.isdir(FRAMES_DIR) else 0
    }


@app.get("/api/vehicles")
async def list_vehicles(
    query: Optional[str] = Query(None, description="Search by Vehicle ID or Camera key"),
    min_cameras: Optional[int] = Query(None, description="Filter by minimum cameras visited"),
    reid_label: Optional[str] = Query(None, description="Filter by Re-ID label (HIGH, MEDIUM, LOW)")
):
    """Retrieve all tracked vehicles with optional filtering."""
    journeys = load_journeys()
    results = []
    
    for vid, j in journeys.items():
        if query:
            q = query.lower()
            if q not in vid.lower() and q not in j.get("route", "").lower():
                continue
        if min_cameras and j.get("total_cameras", 0) < min_cameras:
            continue
        if reid_label and j.get("reid_label") != reid_label.upper():
            continue
            
        results.append({
            "vehicle_id": j.get("vehicle_id", vid),
            "profile": f"{j.get('vehicle_color', '')} {j.get('vehicle_type', '')}".strip(),
            "total_cameras": j.get("total_cameras", 0),
            "duration_s": j.get("total_journey_duration_s", 0),
            "reid_confidence": j.get("reid_confidence"),
            "reid_label": j.get("reid_label"),
            "route": j.get("route")
        })

    # Sort descending by camera count
    results.sort(key=lambda x: x["total_cameras"], reverse=True)
    return {"count": len(results), "vehicles": results}


@app.get("/api/vehicles/{vehicle_id}")
async def get_vehicle_dossier(vehicle_id: str):
    """Retrieve detailed multi-camera dossier and timeline for a specific vehicle."""
    journeys = load_journeys()
    vid = str(vehicle_id).strip()
    if vid in journeys:
        return journeys[vid]
    raise HTTPException(status_code=404, detail=f"Vehicle #{vehicle_id} not found in database.")


@app.get("/api/analytics")
async def get_surveillance_analytics():
    """Retrieve aggregate movement, corridor transitions, and Re-ID metrics."""
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=500, detail="Database not found.")
        
    conn = sqlite3.connect(DB_PATH)
    df_vehicles = pd.read_sql_query("SELECT * FROM vehicles", conn)
    df_stays = pd.read_sql_query("SELECT * FROM camera_stays", conn)
    df_trans = pd.read_sql_query("SELECT * FROM transitions", conn)
    conn.close()

    journeys = load_journeys()
    confs = [j.get("reid_confidence") for j in journeys.values() if j.get("reid_confidence") is not None]

    top_cams = df_stays["camera_key"].value_counts().head(10).to_dict()
    df_trans["pair"] = df_trans["from_camera"] + " -> " + df_trans["to_camera"]
    top_trans = df_trans["pair"].value_counts().head(10).to_dict()

    return {
        "fleet_metrics": {
            "total_vehicles": len(df_vehicles),
            "total_cameras": df_stays["camera_key"].nunique(),
            "avg_cameras_per_vehicle": round(float(df_vehicles["total_cameras"].mean()), 2),
            "avg_journey_duration_s": round(float(df_vehicles["total_duration_s"].mean()), 2),
            "avg_reid_confidence_percent": round(float(sum(confs) / len(confs) * 100), 2) if confs else 0.0
        },
        "top_visited_cameras": top_cams,
        "top_camera_corridors": top_trans,
        "heading_distribution": df_stays["direction"].value_counts().to_dict(),
        "vehicle_type_distribution": df_vehicles["vehicle_type"].value_counts().to_dict()
    }


@app.get("/api/provenance")
async def get_provenance_audit():
    """Retrieve full pipeline provenance audit manifest."""
    if os.path.exists(PROVENANCE_MANIFEST):
        with open(PROVENANCE_MANIFEST, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Provenance manifest not generated.")


def start_server(host="0.0.0.0", port=8000):
    print("=" * 80)
    print("OMERTA - MULTI-CAMERA SURVEILLANCE DEPLOYMENT SERVER")
    print("=" * 80)
    print(f"Local Access:   http://localhost:{port}")
    print(f"Network Access: http://127.0.0.1:{port}")
    print(f"API Docs:       http://localhost:{port}/docs")
    print("=" * 80)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    start_server(host="0.0.0.0", port=port)
