# Set up this repo on a Windows laptop:
#   1. create .venv with Python 3.12 and install requirements.txt
#   2. copy calibration\*.json to where lerobot looks for them
#
# Run from the repo folder:
#   powershell -ExecutionPolicy Bypass -File install.ps1
# Re-running is safe: an existing .venv is reused, and a calibration that
# differs from the repo's is backed up before being replaced.

$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot

# --- 1. Python environment -------------------------------------------------
$venvPy = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv (Join-Path $repo ".venv")
    } else {
        $v = & python --version 2>&1
        if ($v -notmatch "Python 3\.12") {
            throw "Need Python 3.12 (found: $v). Install it from python.org, with the 'py' launcher."
        }
        & python -m venv (Join-Path $repo ".venv")
    }
}
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r (Join-Path $repo "requirements.txt")

# --- 2. Calibrations -------------------------------------------------------
$root = Join-Path $env:USERPROFILE ".cache\huggingface\lerobot\calibration"
$targets = @{
    "wafer_follower.json" = Join-Path $root "robots\so_follower"
    "wafer_leader.json"   = Join-Path $root "teleoperators\so_leader"
}
foreach ($name in $targets.Keys) {
    $src = Join-Path $repo "calibration\$name"
    $dir = $targets[$name]
    $dst = Join-Path $dir $name
    New-Item -ItemType Directory -Force $dir | Out-Null
    if (Test-Path $dst) {
        if ((Get-FileHash $src).Hash -eq (Get-FileHash $dst).Hash) {
            Write-Host "calibration $name already in place"
            continue
        }
        $backup = Join-Path $dir ("{0}.{1}.json" -f [IO.Path]::GetFileNameWithoutExtension($name), (Get-Date -Format yyyyMMdd_HHmmss))
        Move-Item $dst $backup
        Write-Host "existing $name differed; kept as $backup"
    }
    Copy-Item $src $dst
    Write-Host "calibration $name -> $dir"
}

Write-Host ""
Write-Host "Done. Plug in both arms (USB-C data cables + their own power), then:"
Write-Host "  .venv\Scripts\python.exe scan.py"
