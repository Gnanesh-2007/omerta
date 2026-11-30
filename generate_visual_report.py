import os
import re
import csv
import base64
import pandas as pd

# ============================================================
# OMERTA - VISUAL HTML REPORT GENERATOR
# Generates an interactive web report with crop thumbnails
# ============================================================

SUMMARY_CSV = "vehicle_plate_summary.csv"
IMAGE_CSV = "vehicle_plate_results_improved.csv"
REPORT_HTML = "omerta_visual_report.html"


def image_to_base64(path):
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


def generate_html_report():
    if not os.path.exists(SUMMARY_CSV) or not os.path.exists(IMAGE_CSV):
        print("Error: CSV result files not found.")
        return

    df_sum = pd.read_csv(SUMMARY_CSV)
    df_img = pd.read_csv(IMAGE_CSV)

    df_sum = df_sum.sort_values(by="Weighted_Score", ascending=False).reset_index(drop=True)

    html_rows = []

    for _, row in df_sum.head(50).iterrows():
        v_id = str(row["Vehicle_ID"])
        plate = row["Final_Plate_Number"]
        score = row["Weighted_Score"]
        votes = row["Votes"]
        cams = row["Distinct_Cameras"]
        all_reads = row["All_OCR_Readings"]

        # Find matching images
        matches = df_img[df_img["Vehicle_ID"].astype(str) == v_id]
        crop_thumbnails = []

        for _, img_r in matches.head(4).iterrows():
            src_path = img_r["Source_Path"]
            cam = img_r["Camera"]
            reading = img_r["Plate_Number"] if pd.notna(img_r["Plate_Number"]) else "-"
            dims = img_r["Dimensions"]

            if os.path.exists(src_path):
                b64 = image_to_base64(src_path)
                thumb = f"""
                <div style="display:inline-block; margin:4px; text-align:center; background:#1e293b; padding:6px; border-radius:6px;">
                    <img src="data:image/jpeg;base64,{b64}" style="max-height:55px; max-width:130px; border-radius:3px; display:block; margin:auto;" />
                    <div style="font-size:10px; color:#94a3b8; margin-top:3px;">{cam} ({dims})</div>
                    <div style="font-size:11px; font-weight:bold; color:#38bdf8;">{reading}</div>
                </div>
                """
                crop_thumbnails.append(thumb)

        thumbs_html = "".join(crop_thumbnails) if crop_thumbnails else "<span style='color:#64748b;'>No crops available</span>"

        html_rows.append(f"""
        <tr>
            <td style="font-weight:bold; color:#f8fafc;">#{v_id}</td>
            <td><span class="plate-badge">{plate}</span></td>
            <td><span class="score-badge">{score}</span></td>
            <td>{votes}</td>
            <td>{cams}</td>
            <td><div style="display:flex; flex-wrap:wrap;">{thumbs_html}</div></td>
            <td style="font-size:11px; color:#94a3b8; max-width:180px; word-break:break-all;">{all_reads}</td>
        </tr>
        """)

    table_body = "\n".join(html_rows)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Omerta - Multi-Camera ALPR Visual Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #0f172a;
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
        .stat-value {{ font-size: 24px; font-weight: bold; color: #38bdf8; }}
        .stat-label {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: #1e293b;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid #334155;
        }}
        th {{
            background: #0f172a;
            padding: 14px 12px;
            text-align: left;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            border-bottom: 1px solid #334155;
        }}
        td {{
            padding: 12px;
            border-bottom: 1px solid #334155;
            font-size: 13px;
            vertical-align: middle;
        }}
        tr:hover {{ background: #243248; }}
        .plate-badge {{
            background: #facc15;
            color: #000;
            padding: 4px 10px;
            border-radius: 4px;
            font-family: monospace;
            font-weight: bold;
            font-size: 14px;
            letter-spacing: 1px;
            border: 1px solid #ca8a04;
        }}
        .score-badge {{
            background: #0369a1;
            color: #e0f2fe;
            padding: 3px 8px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 600;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🚗 OMERTA — Multi-Camera ALPR Visual Dossier</h1>
        <p>Evidence aggregation and license plate consensus across surveillance network</p>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{len(df_sum)}</div>
                <div class="stat-label">Unique Vehicles Mapped</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(df_img)}</div>
                <div class="stat-label">High-Resolution Plate Crops</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(df_sum[df_sum['Distinct_Cameras'] > 1])}</div>
                <div class="stat-label">Multi-Camera Cross-Verified</div>
            </div>
        </div>
    </div>

    <table>
        <thead>
            <tr>
                <th>Vehicle ID</th>
                <th>Final License Plate</th>
                <th>Weighted Score</th>
                <th>Votes</th>
                <th>Cameras</th>
                <th>Sample Plate Evidence</th>
                <th>All Readings</th>
            </tr>
        </thead>
        <tbody>
            {table_body}
        </tbody>
    </table>
</body>
</html>
"""

    with open(REPORT_HTML, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Visual Report generated successfully: {os.path.abspath(REPORT_HTML)}")


if __name__ == "__main__":
    generate_html_report()
