@echo off
title Argon Quant V5 - Apex High-Risk HFT Trading Bot (Port 8420)
color 0B
echo ===============================================================================
echo   ARGON QUANT V5 - APEX HIGH-RISK HFT DAY-TRADING BOT (PORT 8420)
echo ===============================================================================
echo.
echo   [1] Starting live Bybit V5 + Yahoo Equities + X/WSB Intelligence Feeds...
echo   [2] Launching Mission Control Web UI at http://127.0.0.1:8420 (Mirror: 23847)...
echo.
cd /d "e:\unity\ai_workspace\trading-bot"
start "" "http://127.0.0.1:8420"
python main.py --port 8420
pause
