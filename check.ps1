# Code check
# Runs every free check in one go: Postgres, migrations, Ruff, mypy, web checks and the tests. Never calls a paid AI API.
# -Quick skips Docker and runs only the tests that don't need the database.

param(
    [switch]$Quick
)

$root = $PSScriptRoot
$api = Join-Path $root 'api'
$web = Join-Path $root 'web'
$python = Join-Path $api '.venv\Scripts\python.exe'
$ruff = Join-Path $api '.venv\Scripts\ruff.exe'
$mypy = Join-Path $api '.venv\Scripts\mypy.exe'

$missing = @()
foreach ($tool in @($python, $ruff, $mypy)) {
    if (-not (Test-Path $tool)) { $missing += $tool }
}
foreach ($command in @('docker', 'npm.cmd')) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { $missing += $command }
}
if ($Quick) { $missing = $missing | Where-Object { $_ -ne 'docker' } }
if ($missing) {
    Write-Host "Missing: $($missing -join ', ')" -ForegroundColor Red
    exit 1
}

$steps = @(
    @{ Name = 'Start Postgres with pgvector'; Folder = $root; Full = $true; Run = { docker compose up -d --wait db } }
    @{ Name = 'Database migrations'; Folder = $api; Full = $true; Run = { & $python -m alembic upgrade head } }
    @{ Name = 'Ruff lint'; Folder = $api; Run = { & $ruff check . } }
    @{ Name = 'Ruff format check'; Folder = $api; Run = { & $ruff format --check . } }
    @{ Name = 'mypy'; Folder = $api; Run = { & $mypy } }
    @{ Name = 'Web checks (ESLint, Stylelint, tsc, Prettier)'; Folder = $web; Run = { npm.cmd run check } }
    @{ Name = 'Tests without the database'; Folder = $api; QuickOnly = $true; Run = { & $python -m pytest -q -m 'not database' } }
    @{ Name = 'Tests on Postgres'; Folder = $api; Full = $true; Run = { & $python -m pytest -q } }
)

$selected = @($steps | Where-Object { if ($Quick) { -not $_.Full } else { -not $_.QuickOnly } })
$total = [Diagnostics.Stopwatch]::StartNew()
$number = 0

foreach ($step in $selected) {
    $number++
    Write-Host ""
    Write-Host "[$number/$($selected.Count)] $($step.Name)" -ForegroundColor Cyan
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $global:LASTEXITCODE = 0
    Push-Location $step.Folder
    try {
        & $step.Run
    }
    finally {
        Pop-Location
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "FAILED: $($step.Name) (exit code $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "$($number - 1) of $($selected.Count) passed before it, $([int]$total.Elapsed.TotalSeconds) s" -ForegroundColor Red
        exit 1
    }
    Write-Host "OK in $([math]::Round($timer.Elapsed.TotalSeconds, 1)) s" -ForegroundColor Green
}

$mode = if ($Quick) { ' (quick: no Docker or Postgres tests)' } else { '' }
Write-Host ""
Write-Host "All $($selected.Count) of $($selected.Count) checks passed in $([int]$total.Elapsed.TotalSeconds) s$mode" -ForegroundColor Green
