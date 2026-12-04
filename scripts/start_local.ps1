# Launch FastAPI backend (port 8000) and Streamlit dashboard (port 8501) locally
$ErrorActionPreference = "Stop"

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$api = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000" -PassThru

Write-Host "Starting Streamlit dashboard on http://127.0.0.1:8501 ..." -ForegroundColor Green
$dash = Start-Process -FilePath "python" -ArgumentList "-m", "streamlit", "run", "dashboard/app.py", "--server.port", "8501", "--server.headless", "true" -PassThru

Write-Host "Both services started. Press Enter to stop both servers."
Read-Host | Out-Null

Stop-Process -Id $api.Id -Force -ErrorAction SilentlyContinue
Stop-Process -Id $dash.Id -Force -ErrorAction SilentlyContinue
