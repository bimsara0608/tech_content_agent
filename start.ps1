$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "  Tech Content Agent - Pack & Go Launcher " -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# 1. Ensure virtual environment exists
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[1/4] Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[1/4] Virtual environment found." -ForegroundColor Green
}

$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$env:PATH = (Join-Path $PSScriptRoot ".venv\Scripts") + ";" + $env:PATH

# 2. Install package dependencies if needed
$InstalledMarker = Join-Path $PSScriptRoot ".venv\.tca_installed"
$NeedsInstall = (-not (Test-Path $InstalledMarker)) -or ((Get-Item "pyproject.toml").LastWriteTimeUtc -gt (Get-Item $InstalledMarker).LastWriteTimeUtc)
if ($NeedsInstall) {
    Write-Host "[2/4] Installing dependencies (pip install -e .)..." -ForegroundColor Yellow
    & $Py -m pip install --upgrade pip
    & $Py -m pip install -e .
    New-Item -ItemType File -Path $InstalledMarker -Force | Out-Null
} else {
    Write-Host "[2/4] Dependencies already installed." -ForegroundColor Green
}

# 3. Ensure .env exists
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host ""
    Write-Host "[!] Created .env from .env.example." -ForegroundColor Yellow
    Write-Host "    Please edit .env with your TELEGRAM_BOT_TOKEN, AUTHORIZED_USER_IDS, and LLM settings," -ForegroundColor Yellow
    Write-Host "    then run .\start.ps1 again." -ForegroundColor Yellow
    exit 1
} else {
    Write-Host "[3/4] Configuration (.env) found." -ForegroundColor Green
}

# 4. Check FFmpeg
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[WARN] FFmpeg was not found in PATH. Video rendering requires FFmpeg." -ForegroundColor Red
    Write-Host "       Install via: winget install Gyan.FFmpeg" -ForegroundColor Yellow
}

# 5. Initialize DB if missing and launch
if (-not (Test-Path "data\db\tech_content_agent.db")) {
    Write-Host "[4/4] Initializing SQLite database..." -ForegroundColor Yellow
    & $Py -m src.cli init-db
} else {
    Write-Host "[4/4] Database found." -ForegroundColor Green
}

Write-Host ""
Write-Host "Starting Tech Content Agent..." -ForegroundColor Cyan
& $Py -m src.cli run
