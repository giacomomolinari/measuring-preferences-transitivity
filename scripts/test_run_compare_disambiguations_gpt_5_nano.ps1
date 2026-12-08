$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$experimentsDir = Join-Path $repoRoot "src\experiments"
$runDir         = Join-Path $repoRoot "outputs\openai\gpt-5-nano"
$positivePath   = Join-Path $runDir "disambiguated\disambiguation.json"
$negativePath   = Join-Path $runDir "disambiguated_negative\disambiguation.json"
$outputFile     = Join-Path $runDir "comparison.json"
$optionsPath    = Join-Path $repoRoot "options\options.json"

$env:PYTHONPATH = Join-Path $repoRoot "src"

Push-Location $experimentsDir
try {
    Write-Host "`n=== Comparing positive and negative pittance disambiguations (offline, no API calls) ===" -ForegroundColor Cyan
    python compare_disambiguations.py `
      --positive_path $positivePath `
      --negative_path $negativePath `
      --output_file $outputFile `
      --options_path $optionsPath
    if ($LASTEXITCODE -ne 0) { throw "Comparison failed with exit code $LASTEXITCODE" }
    Write-Host "`nCommand completed successfully." -ForegroundColor Green
}
finally {
    Pop-Location
}
