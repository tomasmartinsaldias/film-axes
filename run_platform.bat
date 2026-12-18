@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ========================================
echo   Film-Axes - Iniciar / Reiniciar
echo ========================================
echo.

:: 1. Entorno virtual (.venv)
echo [1/5] Verificando entorno virtual (.venv)...
if not exist ".venv\Scripts\activate.bat" (
    echo   No se encontro .venv. Creando entorno virtual...
    where uv >nul 2>&1
    if !errorlevel! equ 0 (
        uv venv .venv
    ) else (
        python -m venv .venv
    )
    if !errorlevel! neq 0 (
        echo   [ERROR] No se pudo crear el entorno virtual. Verifica que Python o uv esten instalados.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
if !errorlevel! neq 0 (
    echo   [ERROR] No se pudo activar el entorno virtual .venv.
    pause
    exit /b 1
)
echo   Entorno virtual activado.

:: 2. Dependencias del Backend (Python)
echo [2/5] Verificando dependencias del Backend...
python -c "import fastapi, httpx, numpy, onnxruntime, polars, pydantic, yaml, scipy, snowballstemmer, tokenizers, uvicorn, contracts, ml, backend" >nul 2>&1
if !errorlevel! neq 0 (
    echo   Faltan dependencias del Backend. Instalando...
    where uv >nul 2>&1
    if !errorlevel! equ 0 (
        uv pip install -e .
    ) else (
        python -m pip install -e .
    )
    if !errorlevel! neq 0 (
        echo   [ERROR] Fallo la instalacion de dependencias del Backend.
        pause
        exit /b 1
    )
) else (
    echo   Dependencias del Backend OK.
)

:: 3. Dependencias del Frontend (Node.js)
echo [3/5] Verificando dependencias del Frontend...
where npm >nul 2>&1
if !errorlevel! neq 0 (
    echo   [ERROR] npm no esta instalado o no se encuentra en el PATH.
    pause
    exit /b 1
)

if not exist "frontend\node_modules\next" (
    echo   Faltan dependencias del Frontend. Ejecutando npm install...
    pushd frontend
    call npm install
    set "NPM_ERR=!errorlevel!"
    popd
    if !NPM_ERR! neq 0 (
        echo   [ERROR] Fallo npm install en frontend.
        pause
        exit /b 1
    )
) else (
    echo   Dependencias del Frontend OK.
)

:: 4. Detener procesos previos
echo [4/5] Deteniendo procesos previos en puertos 8000 y 3000...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo   Cerrando backend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":3000 " ^| findstr "LISTENING"') do (
    echo   Cerrando frontend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)

:: 5. Iniciar Backend y Frontend
echo [5/5] Iniciando Backend (FastAPI en puerto 8000) y Frontend (Next.js en puerto 3000)...
start "Film-Axes Backend" cmd /k "cd /d "%~dp0" && call ".venv\Scripts\activate.bat" && python -m uvicorn backend.app:app --reload --port 8000"
start "Film-Axes Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Plataforma iniciada:
echo   - Frontend: http://localhost:3000
echo   - Backend:  http://localhost:8000
echo   - API Docs: http://localhost:8000/docs
echo.
endlocal
