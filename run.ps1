<#
One-file setup + launcher for Windows (PowerShell 5.1+). Same modes as run.sh on Linux/macOS.

  .\run.ps1              set up whatever is missing, then serve UI + API on one port (default 8000)
  .\run.ps1 dev          same setup, then hot-reload dev servers (API :8000, UI :5173)
  .\run.ps1 setup        set up only (venvs, model export, npm install, UI build), don't start
  .\run.ps1 check [img]  smoke-test the exported models with the backend's inference code
  .\run.ps1 test         run the backend test suite

Every step is skipped when already done, so re-running is cheap.
If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\run.ps1

Environment overrides (e.g. $env:PORT = "9000"):
  PORT=8000, HOST=127.0.0.1   keep 127.0.0.1: the app has no login
  SKIP_MODELS=1               don't export model weights (the app runs; AI buttons show "unavailable")
  FORCE_CPU=1                 use CPU onnxruntime even if an NVIDIA GPU is present
  YOLO_WEIGHTS, YOLO_EXTRA_WEIGHTS, YOLO_OPEN_WEIGHTS, SAM_MODEL   which weights to export (see run.sh)
  REPORT_API_TOKEN            lock the read-only report interface (/report) with a token
Needs Python 3.11+ and Node 20+ (winget install Python.Python.3.12 OpenJS.NodeJS.LTS).
#>
param(
    [string]$Mode = "serve",
    [string]$Image = ""
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

function Get-Setting([string]$Name, [string]$Default) {
    $v = [Environment]::GetEnvironmentVariable($Name)
    if ($null -eq $v) { return $Default }
    return $v
}

$Port = Get-Setting "PORT" "8000"
$HostAddr = Get-Setting "HOST" "127.0.0.1"
$Weights = Join-Path $Root "models\weights"
$YoloWeights = Get-Setting "YOLO_WEIGHTS" "yolov8s-oiv7.pt"
$YoloExtraWeights = Get-Setting "YOLO_EXTRA_WEIGHTS" "yolo26n.pt"      # "" = off
$YoloOpenWeights = Get-Setting "YOLO_OPEN_WEIGHTS" "yoloe-11s-seg-pf.pt" # "" = off
$extra = @()
if ($YoloExtraWeights) { $extra += "yolo_coco.onnx" }
if ($YoloOpenWeights) { $extra += "yolo_open.onnx" }
$env:YOLO_EXTRA_MODEL = $extra -join ","

$BackendPy = Join-Path $Root "backend\.venv\Scripts\python.exe"

function Write-Step([string]$Msg) { Write-Host "`n==> $Msg" -ForegroundColor Cyan }
function Stop-Run([string]$Msg) { Write-Host "error: $Msg" -ForegroundColor Red; exit 1 }

# Native programs don't throw in PowerShell 5.1; stop on a non-zero exit code.
# Plain functions (no param block) so flags like -m pass through in $args.
function Invoke-Native {
    $Exe = $args[0]; $Rest = @($args | Select-Object -Skip 1)
    # Local "Continue": in 5.1 any stderr line (e.g. a pip warning) would otherwise stop the script.
    $ErrorActionPreference = "Continue"
    & $Exe @Rest 2>&1 | ForEach-Object { "$_" } | Out-Host
    if ($LASTEXITCODE -ne 0) { Stop-Run "$Exe $($Rest -join ' ') failed (exit $LASTEXITCODE)" }
}

# Run a native program, ignore its output and exit code; returns $true on exit 0.
function Invoke-Quiet {
    $Exe = $args[0]; $Rest = @($args | Select-Object -Skip 1)
    $ErrorActionPreference = "Continue"
    & $Exe @Rest *> $null
    return ($LASTEXITCODE -eq 0)
}

function Get-TextHash([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $bytes = $sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Text))
    return ([BitConverter]::ToString($bytes) -replace "-", "").ToLower()
}

function Read-Stamp([string]$Path) {
    if (Test-Path $Path) { return (Get-Content $Path -Raw).Trim() }
    return ""
}

function Test-Gpu {
    if ($env:FORCE_CPU) { return $false }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $false }
    return (Invoke-Quiet nvidia-smi -L)
}

function Find-Python {
    # Prefer versions that onnxruntime ships wheels for; the newest Python often has none yet.
    foreach ($cand in @(@("py", "-3.12"), @("py", "-3.13"), @("py", "-3.11"), @("py", "-3"), @("python"))) {
        $exe = $cand[0]
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        $pre = @($cand | Select-Object -Skip 1)
        if (Invoke-Quiet $exe @pre -c "import sys; sys.exit(sys.version_info < (3, 11))") { return , $cand }
    }
    Stop-Run "Python 3.11+ not found (winget install Python.Python.3.12)"
}

function New-Venv([string]$Dir) {
    if (Test-Path (Join-Path $Dir "Scripts\python.exe")) { return }
    $py = Find-Python
    $pre = @($py | Select-Object -Skip 1)
    Invoke-Native $py[0] @pre -m venv $Dir
}

# ---------------------------------------------------------------- models
function Export-Models {
    if ($env:SKIP_MODELS) { Write-Step "Skipping model export (SKIP_MODELS set)"; return }
    # <name>.source records which weights <name>.onnx came from, so new weights re-export it.
    function Test-Stale([string]$Name, [string]$W) {
        if (-not $W) { return $false }
        if (-not (Test-Path "$Weights\$Name.onnx")) { return $true }
        return ((Read-Stamp "$Weights\$Name.source") -ne $W)
    }
    $yolo = @(@("yolo", $YoloWeights), @("yolo_coco", $YoloExtraWeights), @("yolo_open", $YoloOpenWeights))
    $staleYolo = @($yolo | Where-Object { Test-Stale $_[0] $_[1] })
    $needSam = -not ((Test-Path "$Weights\sam_encoder.onnx") -and (Test-Path "$Weights\sam_decoder.onnx"))
    $needOwl = -not ((Test-Path "$Weights\owlv2.onnx") -and (Test-Path "$Weights\owlv2_text.onnx"))
    if ($staleYolo.Count -eq 0 -and -not $needSam -and -not $needOwl) {
        Write-Step "Model weights present in models\weights"
        return
    }
    Write-Step "Exporting model weights (one time, downloads ~1-3 GB of export tooling)"
    New-Venv ".venv-export"
    $py = Join-Path $Root ".venv-export\Scripts\python.exe"
    $env:SAM2_BUILD_CUDA = "0"
    Invoke-Native $py -m pip install -q --upgrade pip
    Invoke-Native $py -m pip install -q -r models\requirements-export.txt
    $ckpt = Join-Path $Root "models\checkpoints"
    New-Item -ItemType Directory -Force $ckpt, $Weights | Out-Null
    foreach ($y in $staleYolo) {
        # Ultralytics downloads the .pt into the cwd; keep it in models\checkpoints.
        Push-Location $ckpt
        try { Invoke-Native $py ..\export_yolo.py --weights $y[1] --out "$Weights\$($y[0]).onnx" }
        finally { Pop-Location }
        Set-Content -Path "$Weights\$($y[0]).source" -Value $y[1] -Encoding ascii
    }
    if ($needSam) {
        $model = Get-Setting "SAM_MODEL" "sam2.1_hiera_tiny"
        $pt = Join-Path $ckpt "$model.pt"
        if (-not (Test-Path $pt)) {
            # Official Meta checkpoint location (facebookresearch/sam2 download_ckpts.sh)
            Invoke-WebRequest -UseBasicParsing -OutFile $pt "https://dl.fbaipublicfiles.com/segment_anything_2/092824/$model.pt"
        }
        Invoke-Native $py -m samexporter.export_sam2 --checkpoint $pt --output_encoder "$Weights\sam_encoder.onnx" `
            --output_decoder "$Weights\sam_decoder.onnx" --model_type $model
    }
    if ($needOwl) { Invoke-Native $py models\export_owlv2.py }
}

# ---------------------------------------------------------------- backend
function Initialize-Backend {
    $ort = "onnxruntime"
    if (Test-Gpu) { $ort = "onnxruntime-gpu[cuda,cudnn]" }
    $want = Get-TextHash (((Get-Content backend\requirements.txt, backend\requirements-dev.txt -Raw) -join "") + $ort)
    New-Venv "backend\.venv"
    $stamp = "backend\.venv\.deps-stamp"
    if ((Read-Stamp $stamp) -ne $want) {
        Write-Step "Installing backend dependencies ($ort)"
        Invoke-Native $BackendPy -m pip install -q --upgrade pip
        # CPU and GPU builds conflict; remove both before installing the wanted one.
        Invoke-Quiet $BackendPy -m pip uninstall -q -y onnxruntime onnxruntime-gpu | Out-Null
        Invoke-Native $BackendPy -m pip install -q -r backend\requirements-dev.txt $ort
        Set-Content -Path $stamp -Value $want -Encoding ascii
    } else {
        Write-Step "Backend dependencies up to date"
    }
    if ((Test-Gpu) -and -not $env:ORT_PROVIDERS) { $env:ORT_PROVIDERS = "CUDAExecutionProvider,CPUExecutionProvider" }
}

# ---------------------------------------------------------------- frontend
function Initialize-Frontend {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Stop-Run "Node 20+ not found (winget install OpenJS.NodeJS.LTS)" }
    $major = [int](& node -p "process.versions.node.split('.')[0]")
    if ($major -lt 20) { Stop-Run "Node $(& node --version) is too old; install Node 20+ (winget install OpenJS.NodeJS.LTS)" }
    $want = Get-TextHash ((Get-Content frontend\package-lock.json -Raw) + (& node --version))
    $stamp = "frontend\node_modules\.deps-stamp"
    if ((Read-Stamp $stamp) -ne $want) {
        Write-Step "Installing frontend dependencies (npm ci)"
        Push-Location frontend
        try { Invoke-Native npm.cmd ci --no-audit --no-fund } finally { Pop-Location }
        Set-Content -Path $stamp -Value $want -Encoding ascii
    } else {
        Write-Step "Frontend dependencies up to date"
    }
}

function Build-Frontend {
    $files = @(Get-ChildItem frontend\src -Recurse -File) + @(Get-Item frontend\index.html, frontend\vite.config.ts, frontend\package-lock.json)
    $text = ($files | Sort-Object FullName | ForEach-Object { Get-Content $_.FullName -Raw }) -join ""
    $want = Get-TextHash $text
    if ((Test-Path frontend\dist\index.html) -and ((Read-Stamp frontend\dist\.build-stamp) -eq $want)) {
        Write-Step "UI build up to date"
        return
    }
    Write-Step "Building UI"
    Push-Location frontend
    try { Invoke-Native npm.cmd run build } finally { Pop-Location }
    Set-Content -Path frontend\dist\.build-stamp -Value $want -Encoding ascii
}

# ---------------------------------------------------------------- run
function Show-Urls([string]$P) {
    Write-Host ""
    Write-Host "  Local:       http://localhost:$P/"
    if (Test-Path report_api) {
        $q = ""
        if ($env:REPORT_API_TOKEN) { $q = "?token=$($env:REPORT_API_TOKEN)" }
        Write-Host "  Report data: http://localhost:$Port/report/summary.md$q"
    }
    Write-Host ""
}

function Start-Serve {
    Build-Frontend
    Write-Step "Starting FlowMark (UI + API) on ${HostAddr}:$Port"
    Show-Urls $Port
    Push-Location backend
    try { & $BackendPy -m uvicorn app.main:app --host $HostAddr --port $Port } finally { Pop-Location }
}

function Start-Dev {
    Write-Step "Starting dev servers: API ${HostAddr}:$Port (reload), UI ${HostAddr}:5173 (hot reload)"
    $api = Start-Process -FilePath $BackendPy -WorkingDirectory (Join-Path $Root "backend") -NoNewWindow -PassThru `
        -ArgumentList "-m", "uvicorn", "app.main:app", "--reload", "--host", $HostAddr, "--port", $Port
    try {
        Show-Urls 5173
        $env:VITE_API_PROXY = "http://localhost:$Port"
        Push-Location frontend
        try { & npx.cmd vite --host $HostAddr --port 5173 } finally { Pop-Location }
    } finally {
        # uvicorn --reload runs a child process; stop the whole tree.
        & taskkill /PID $api.Id /T /F *> $null
    }
}

function Test-Models([string]$Img) {
    if (-not $Img) {
        $Img = Join-Path $env:TEMP "annotator-check.jpg"
        if (-not (Test-Path $Img)) { Invoke-WebRequest -UseBasicParsing -OutFile $Img "https://ultralytics.com/images/bus.jpg" }
    }
    $Img = (Resolve-Path $Img).Path
    Write-Step "Smoke-testing models on $Img"
    Push-Location backend
    try { Invoke-Native $BackendPy -m scripts.check_models $Img } finally { Pop-Location }
}

function Invoke-Tests {
    Push-Location backend
    try { Invoke-Native $BackendPy -m pytest -q } finally { Pop-Location }
}

switch ($Mode) {
    "serve" { Export-Models; Initialize-Backend; Initialize-Frontend; Start-Serve }
    "dev"   { Export-Models; Initialize-Backend; Initialize-Frontend; Start-Dev }
    "setup" { Export-Models; Initialize-Backend; Initialize-Frontend; Build-Frontend; Write-Step "Setup complete. Start with .\run.ps1" }
    "check" { Initialize-Backend; Test-Models $Image }
    "test"  { Initialize-Backend; Invoke-Tests }
    default { Get-Help $PSCommandPath; exit 1 }
}
