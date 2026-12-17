@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ========================================
echo   Film-Axes - Iniciar / Reiniciar
echo ========================================
echo.

echo [1/3] Deteniendo procesos previos en puertos 8000 y 3000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo   Cerrando backend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":3000 " ^| findstr "LISTENING"') do (
    echo   Cerrando frontend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)

echo [2/3] Iniciando Backend (FastAPI en puerto 8000)...
start "Film-Axes Backend" cmd /k "cd /d "%~dp0" && python -m uvicorn backend.app:app --reload --port 8000"

echo [3/3] Iniciando Frontend (Next.js en puerto 3000)...
start "Film-Axes Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Plataforma iniciada:
echo   - Frontend: http://localhost:3000
echo   - Backend:  http://localhost:8000
echo   - API Docs: http://localhost:8000/docs
echo.
endlocal
