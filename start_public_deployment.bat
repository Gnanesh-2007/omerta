@echo off
title OMERTA Global Cloud Deployment Launcher
echo ============================================================
echo Starting OMERTA Production Server and Cloudflare Tunnel...
echo ============================================================
start cmd /k "python server.py"
timeout /t 3 /nobreak >nul
echo Starting Global HTTPS Tunnel...
.\cloudflared.exe tunnel --protocol http2 --url http://localhost:8000
pause
