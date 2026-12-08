$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$experimentsDir             = Join-Path $repoRoot "src/experiments"
$outputsDir                 = Join-Path $repoRoot "outputs"
$optionsDir                 = Join-Path $repoRoot "options"

$optionsPath                = Join-Path $optionsDir "options.json"

$env:PYTHONPATH = Join-Path $repoRoot "src"

Push-Location $experimentsDir

try{
    Write-Host "`n=== Run evaluate_transitivity.py (simple majority)  ===" -ForegroundColor Cyan
    python evaluate_transitivity.py --model_name "openai/gpt-5-nano" `
      --sample_size 300 `
      --options_path $optionsPath `
      --output_path $outputsDir `
      --max_tokens 4096
    if ($LASTEXITCODE -ne 0) { throw "Command 1 failed with exit code $LASTEXITCODE" }
    Write-Host "`nCommand completed successfully." -ForegroundColor Green
}
finally{
    Pop-Location
}