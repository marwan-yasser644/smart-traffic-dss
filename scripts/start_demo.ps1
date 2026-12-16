<#
.SYNOPSIS
  Start the STCP-DSS demo: FastAPI backend (port 8000) + Next.js dashboard (port 3000).

.DESCRIPTION
  Checks prerequisites, builds the dashboard if needed, starts both servers, waits until they
  respond, and opens the browser. Press Ctrl+C to stop both. Logs go to logs/.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1
  powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1 -Rebuild -NoBrowser
#>
param(
    [switch]$Rebuild,
    [switch]$NoBrowser,
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Frontend = Join-Path $Root "frontend"
$Logs = Join-Path $Root "logs"
New-Item -ItemType Directory -Force $Logs | Out-Null

function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }
function Info($msg) { Write-Host "==> $msg" -ForegroundColor Cyan }

function Test-PortBusy([int]$port) {
    [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

function Wait-Http([string]$url, [int]$seconds) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 3
            if ($r.StatusCode -eq 200) { return $true }
        } catch { Start-Sleep -Milliseconds 500 }
    }
    return $false
}

function Stop-Tree($proc) {
    if ($proc -and -not $proc.HasExited) { & taskkill /PID $proc.Id /T /F | Out-Null }
}

# --- prerequisites ---------------------------------------------------------------------
if (-not (Test-Path $Python)) { Fail "Python venv not found at $Python. See README 'Setup'." }
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Fail "Node.js is not on PATH." }
if (-not (Test-Path (Join-Path $Root "reports\models\demo\test_day.csv"))) {
    Fail "Demo artifacts missing (reports/models/demo). Run: python backend/scripts/train_all.py"
}
if (-not (Test-Path (Join-Path $Root "models\forecast_15min.joblib"))) {
    Write-Host "WARNING: models/*.joblib not found. The dashboard still works from precomputed" `
        "outputs; /health will report models_available=false. To create them run:" `
        "python backend/scripts/train_all.py" -ForegroundColor Yellow
}
foreach ($port in @($ApiPort, $WebPort)) {
    if (Test-PortBusy $port) {
        $owner = (Get-NetTCPConnection -LocalPort $port -State Listen | Select-Object -First 1).OwningProcess
        Fail "Port $port is already in use (PID $owner). Stop it first: Stop-Process -Id $owner"
    }
}

# --- frontend build --------------------------------------------------------------------
$env:NEXT_PUBLIC_API_URL = "http://localhost:$ApiPort"
$env:NEXT_TELEMETRY_DISABLED = "1"
Push-Location $Frontend
try {
    if (-not (Test-Path "node_modules")) { Info "Installing frontend dependencies (npm ci)"; & npm ci; if ($LASTEXITCODE) { Fail "npm ci failed" } }
    if ($Rebuild -or -not (Test-Path ".next\BUILD_ID")) {
        Info "Building dashboard (NEXT_PUBLIC_API_URL=$env:NEXT_PUBLIC_API_URL)"
        & npm run build; if ($LASTEXITCODE) { Fail "npm run build failed" }
    }
} finally { Pop-Location }

# --- start servers ---------------------------------------------------------------------
$api = $null; $web = $null
try {
    Info "Starting API on http://127.0.0.1:$ApiPort"
    $api = Start-Process -FilePath $Python -ArgumentList @("backend\scripts\serve.py", "--port", "$ApiPort") `
        -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "$Logs\api.out.log" -RedirectStandardError "$Logs\api.log"
    if (-not (Wait-Http "http://127.0.0.1:$ApiPort/health" 60)) { Fail "API did not start. See logs\api.log" }

    Info "Starting dashboard on http://localhost:$WebPort"
    $nextBin = Join-Path $Frontend "node_modules\next\dist\bin\next"
    $web = Start-Process -FilePath "node" -ArgumentList @("`"$nextBin`"", "start", "-p", "$WebPort") `
        -WorkingDirectory $Frontend -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput "$Logs\web.out.log" -RedirectStandardError "$Logs\web.log"
    if (-not (Wait-Http "http://localhost:$WebPort/" 60)) { Fail "Dashboard did not start. See logs\web.log" }

    Write-Host ""
    Write-Host "STCP-DSS demo is running" -ForegroundColor Green
    Write-Host "  Dashboard: http://localhost:$WebPort"
    Write-Host "  API docs:  http://127.0.0.1:$ApiPort/docs"
    Write-Host "  Logs:      $Logs"
    Write-Host "Press Ctrl+C to stop both servers."
    if (-not $NoBrowser) { Start-Process "http://localhost:$WebPort" }

    while ($true) {
        Start-Sleep -Seconds 2
        if ($api.HasExited) { Fail "API stopped unexpectedly. See logs\api.log" }
        if ($web.HasExited) { Fail "Dashboard stopped unexpectedly. See logs\web.log" }
    }
} finally {
    Info "Stopping servers"
    Stop-Tree $web
    Stop-Tree $api
}
