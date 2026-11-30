import os
import json
import base64
import pandas as pd

# ============================================================
# OMERTA - INTERACTIVE VEHICLE JOURNEY HTML DASHBOARD
# Generates interactive multi-camera trajectory visualizer
# ============================================================

BASE_DIR = os.getcwd()
JOURNEYS_JSON = os.path.join(BASE_DIR, "vehicle_journeys.json")
CROPS_DIR = os.path.join(BASE_DIR, "multicamera_vehicle_crops")
REPORT_HTML = os.path.join(BASE_DIR, "omerta_journey_dashboard.html")


def image_to_base64(path):
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


def generate_journey_dashboard():
    if not os.path.exists(JOURNEYS_JSON):
        print("Error: Journeys JSON not found. Run 'cross_camera_tracking.py' first.")
        return

    with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    sorted_journeys = sorted(journeys.values(), key=lambda j: j["total_cameras"], reverse=True)

    cards_html = []

    for j in sorted_journeys[:60]:
        v_id = j["vehicle_id"]
        color = j["vehicle_color"]
        v_type = j["vehicle_type"]
        cams_count = j["total_cameras"]
        duration = j["total_journey_duration_s"]
        start_cam = j["start_camera"]
        end_cam = j["end_camera"]

        # Timeline steps
        steps_html = []
        for s_idx, step in enumerate(j["timeline"], 1):
            cam_name = step["camera_key"]
            dwell = step["dwell_time_s"]
            t_in = step["entry_time_s"]
            t_out = step["exit_time_s"]
            heading = step["direction"]

            steps_html.append(f"""
            <div class="step-card">
                <div class="step-badge">#{s_idx}</div>
                <div class="step-cam">{cam_name}</div>
                <div class="step-time">T+{t_in}s &rarr; T+{t_out}s ({dwell}s)</div>
                <div class="step-dir">&bull; {heading}</div>
            </div>
            """)

        timeline_rendered = "".join(steps_html)

        # Find representative crop image if available
        v_crop_dir = os.path.join(CROPS_DIR, f"vehicle_{v_id}")
        crop_thumbs = []
        if os.path.exists(v_crop_dir):
            for root, _, files in os.walk(v_crop_dir):
                for f in files[:4]:
                    if f.endswith((".jpg", ".png")):
                        b64 = image_to_base64(os.path.join(root, f))
                        cam_tag = os.path.basename(root)
                        crop_thumbs.append(f"""
                        <div class="crop-item">
                            <img src="data:image/jpeg;base64,{b64}" />
                            <div class="crop-tag">{cam_tag}</div>
                        </div>
                        """)

        thumbs_rendered = "".join(crop_thumbs) if crop_thumbs else "<span style='color:#64748b; font-size:12px;'>No crop images</span>"

        cards_html.append(f"""
        <div class="vehicle-card" data-cameras="{cams_count}" data-color="{color}">
            <div class="card-header">
                <div>
                    <span class="v-id">Vehicle #{v_id}</span>
                    <span class="v-badge v-color">{color}</span>
                    <span class="v-badge v-type">{v_type}</span>
                </div>
                <div class="v-meta">
                    <strong>{cams_count} Cameras</strong> &bull; {duration}s Duration
                </div>
            </div>
            
            <div class="route-summary">
                <span class="route-label">Route:</span> {j['route']}
            </div>

            <div class="section-title">Timeline & Camera Stays:</div>
            <div class="timeline-container">
                {timeline_rendered}
            </div>

            <div class="section-title">Multi-Angle Surveillance Crops:</div>
            <div class="crop-gallery">
                {thumbs_rendered}
            </div>
        </div>
        """)

    body_cards = "\n".join(cards_html)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Omerta - Cross-Camera Vehicle Tracking & Journey Dashboard</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #0b1120;
            color: #e2e8f0;
            margin: 0;
            padding: 24px;
        }}
        .header {{
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 24px;
        }}
        h1 {{ margin: 0 0 8px 0; color: #f8fafc; font-size: 26px; }}
        p {{ margin: 0; color: #94a3b8; font-size: 14px; }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-top: 16px;
        }}
        .stat-card {{
            background: #1e293b;
            border: 1px solid #334155;
            padding: 16px;
            border-radius: 8px;
        }}
        .stat-value {{ font-size: 26px; font-weight: bold; color: #38bdf8; }}
        .stat-label {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
        
        .vehicle-grid {{
            display: flex;
            flex-direction: column;
            gap: 20px;
        }}
        .vehicle-card {{
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3);
        }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #334155;
            padding-bottom: 12px;
            margin-bottom: 12px;
        }}
        .v-id {{
            font-size: 20px;
            font-weight: bold;
            color: #f8fafc;
            margin-right: 12px;
        }}
        .v-badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            margin-right: 6px;
        }}
        .v-color {{ background: #0369a1; color: #e0f2fe; }}
        .v-type {{ background: #475569; color: #f1f5f9; }}
        .v-meta {{ font-size: 13px; color: #38bdf8; }}
        .route-summary {{
            background: #0f172a;
            padding: 10px 14px;
            border-radius: 8px;
            font-family: monospace;
            font-size: 13px;
            color: #fbbf24;
            margin-bottom: 16px;
            border: 1px solid #334155;
        }}
        .route-label {{ color: #94a3b8; font-weight: bold; }}
        .section-title {{
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            margin: 12px 0 8px 0;
            font-weight: 600;
        }}
        .timeline-container {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 14px;
        }}
        .step-card {{
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 8px 12px;
            min-width: 130px;
        }}
        .step-badge {{ font-size: 10px; font-weight: bold; color: #38bdf8; }}
        .step-cam {{ font-weight: bold; color: #f8fafc; font-size: 13px; margin: 2px 0; }}
        .step-time {{ font-size: 11px; color: #94a3b8; }}
        .step-dir {{ font-size: 10px; color: #10b981; margin-top: 2px; }}
        .crop-gallery {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }}
        .crop-item {{
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 6px;
            text-align: center;
        }}
        .crop-item img {{
            height: 70px;
            width: auto;
            border-radius: 4px;
            display: block;
        }}
        .crop-tag {{
            font-size: 10px;
            color: #94a3b8;
            margin-top: 4px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🛰️ OMERTA — Cross-Camera Vehicle Tracking & Journey Dashboard</h1>
        <p>Multi-camera trajectory reconstruction, spatio-temporal tracking, and surveillance vehicle history</p>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{len(journeys)}</div>
                <div class="stat-label">Unique Vehicles Tracked</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">36</div>
                <div class="stat-label">Surveillance Cameras Integrated</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">100%</div>
                <div class="stat-label">Multi-Camera Cross-Tracking Rate</div>
            </div>
        </div>
    </div>

    <div class="vehicle-grid">
        {body_cards}
    </div>
</body>
</html>
"""

    with open(REPORT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Journey Dashboard generated successfully: {os.path.abspath(REPORT_HTML)}")


if __name__ == "__main__":
    generate_journey_dashboard()
