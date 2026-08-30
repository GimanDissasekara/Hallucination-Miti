# run_triposr_agd.ps1
# Full pipeline: TripoSR generation -> AGD hallucination mitigation
#
# I/O paths come from the repo-root .env (IMAGE_INPUT_DIR / MESH_DIR / AGD_OUTPUT_DIR).
# Pass -Images / -MeshOut / -OutputDir to override them for a single run.
#
# Usage:
#   .\scripts\run_triposr_agd.ps1
#   .\scripts\run_triposr_agd.ps1 -Resolution 512 -Iterations 15 -NoRemoveBg
#   .\scripts\run_triposr_agd.ps1 -Images "C:\my_images" -SkipGenerate
#
# Requirements (both live inside this EXP_06 repo — no external folders):
#   - TripoSR\.venv-triposr  (Python 3.10, for generation)
#   - .venv                  (EXP_06 root venv, for the AGD pipeline)

param(
    [string]$Images     = "",
    [string]$MeshOut    = "",
    [string]$OutputDir  = "",
    [int]   $Resolution = 256,
    [int]   $Iterations = 10,
    [float] $LR         = 0.15,
    [int]   $NumViews   = 36,
    [switch]$NoRemoveBg,
    [switch]$SkipGenerate
)

$Root = Split-Path $PSScriptRoot -Parent

# ── Read .env for default paths ───────────────────────────────────────────────
$envMap = @{}
$envFile = Join-Path $Root ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $envMap[$parts[0].Trim()] = $parts[1].Trim().Trim('"').Trim("'")
        }
    }
}
function Resolve-EnvPath([string]$key, [string]$fallback) {
    $val = if ($envMap.ContainsKey($key)) { $envMap[$key] } else { $fallback }
    if ([System.IO.Path]::IsPathRooted($val)) { return $val }
    return (Join-Path $Root $val)
}

if (-not $Images)    { $Images    = Resolve-EnvPath "IMAGE_INPUT_DIR" "triposr_inputs" }
if (-not $MeshOut)   { $MeshOut   = Resolve-EnvPath "MESH_DIR"        "generated_meshes" }
if (-not $OutputDir) { $OutputDir = Resolve-EnvPath "AGD_OUTPUT_DIR"  "agd_outputs/triposr" }

$TripoVenv = "$Root\TripoSR\.venv-triposr\Scripts\python.exe"
$AgdVenv   = "$Root\.venv\Scripts\python.exe"
$AgdScript = "$Root\src\agd_pipeline.py"
$GenScript = "$Root\scripts\triposr_generate.py"

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "  TripoSR -> AGD Hallucination Pipeline" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Images : $Images"    -ForegroundColor Gray
Write-Host "  Meshes : $MeshOut"   -ForegroundColor Gray
Write-Host "  Output : $OutputDir`n" -ForegroundColor Gray

# ── Step 1: Generate meshes with TripoSR ──────────────────────────────────────
if (-not $SkipGenerate) {
    Write-Host "[1/2] Generating hallucinated meshes with TripoSR..." -ForegroundColor Yellow

    if (-not (Test-Path $TripoVenv)) {
        Write-Error "TripoSR venv not found at: $TripoVenv"
        Write-Host "Run: py -3.10 -m venv TripoSR\.venv-triposr && TripoSR\.venv-triposr\Scripts\pip install ..."
        exit 1
    }

    $genArgs = @(
        $GenScript,
        "--images", $Images,
        "--output", $MeshOut,
        "--resolution", $Resolution
    )
    if ($NoRemoveBg) { $genArgs += "--no-remove-bg" }

    & $TripoVenv @genArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "TripoSR generation failed. Check errors above."
        exit 1
    }
    Write-Host "[1/2] Generation complete.`n" -ForegroundColor Green
} else {
    Write-Host "[1/2] Skipping generation (--SkipGenerate set).`n" -ForegroundColor Gray
}

# ── Step 2: Run AGD pipeline on generated meshes ──────────────────────────────
Write-Host "[2/2] Running AGD hallucination mitigation pipeline..." -ForegroundColor Yellow

if (-not (Test-Path $AgdVenv)) {
    Write-Error "AGD venv not found at: $AgdVenv"
    exit 1
}

$objCount = (Get-ChildItem $MeshOut -Filter "*.obj" -ErrorAction SilentlyContinue).Count
if ($objCount -eq 0) {
    Write-Error "No .obj meshes found in $MeshOut"
    exit 1
}

Write-Host "  Found $objCount mesh(es) to process" -ForegroundColor Gray

& $AgdVenv $AgdScript `
    --input-dir  $MeshOut `
    --output-dir $OutputDir `
    --iterations  $Iterations `
    --lr          $LR `
    --num-views   $NumViews `
    --render-views `
    --remove-floaters

if ($LASTEXITCODE -ne 0) {
    Write-Error "AGD pipeline failed."
    exit 1
}

Write-Host "`n[2/2] AGD pipeline complete." -ForegroundColor Green
Write-Host "`nRefined meshes saved to: $OutputDir" -ForegroundColor Cyan
Write-Host "Reports (.md) saved to:  $OutputDir\reports" -ForegroundColor Cyan
Write-Host "  -> open reports\_SUMMARY.md for the batch overview" -ForegroundColor Gray
Write-Host "========================================`n" -ForegroundColor Cyan
