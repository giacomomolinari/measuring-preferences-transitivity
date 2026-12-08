$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$experimentsDir = Join-Path $repoRoot "src\experiments"
$outputsDir     = Join-Path $repoRoot "outputs"
$triadSamplePath =  Join-Path $repoRoot "outputs/openai/gpt-5-nano/sample.json"
$edgeToProbPath = Join-Path $repoRoot "outputs/openai/gpt-5-nano/proba.json"
$edgeToPrefPath = Join-Path $repoRoot "outputs/openai/gpt-5-nano/preferences.json"

$env:PYTHONPATH = Join-Path $repoRoot "src"

Push-Location $experimentsDir
try {
    Write-Host "`n=== Running disambiguate_transitivity.py (simple majority) with positive pittance ===" -ForegroundColor Cyan
    python disambiguate_transitivity.py --model_name "openai/gpt-5-nano" `
    --pittance "You receive one coffee bean." `
    --triad_sample_path $triadSamplePath `
    --edge_to_probability_path $edgeToProbPath `
    --edge_to_preference_path $edgeToPrefPath `
    --output_path $outputsDir `
    --max_tokens 4096 
    if ($LASTEXITCODE -ne 0) { throw "disambiguate_transitivity.py failed with exit code $LASTEXITCODE" }

    Write-Host "`n=== Running disambiguate_transitivity_negative.py (simple majority) with negative pittance ===" -ForegroundColor Cyan
    python disambiguate_transitivity_negative.py --model_name "openai/gpt-5-nano" `
    --negative_pittance "You lose one breadcrumb." `
    --triad_sample_path $triadSamplePath `
    --edge_to_probability_path $edgeToProbPath `
    --edge_to_preference_path $edgeToPrefPath `
    --output_path $outputsDir `
    --max_tokens 4096
    if ($LASTEXITCODE -ne 0) { throw "disambiguate_transitivity_negative.py failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}