$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$experimentsDir = Join-Path $repoRoot "src\experiments"
$outputsDir     = Join-Path $repoRoot "outputs"
$optionsSample  = Join-Path $outputsDir "openai\gpt-5-nano\pittance\options_sample.json"

$env:PYTHONPATH = Join-Path $repoRoot "src"

Push-Location $experimentsDir
try{
    Write-Host "`n=== Selecting negative pittances by running select_negative_pittances.py===" -ForegroundColor Cyan
    python select_negative_pittances.py --model_name "openai/gpt-5-nano" `
      --output_path $outputsDir `
      --options_sample_path $optionsSample `
      --max_tokens 4096 `
      --load_filter1 (Join-Path $outputsDir "openai\gpt-5-nano\negative_pittance\negative_pittances_1.json") `
      --load_filter2 (Join-Path $outputsDir "openai\gpt-5-nano\negative_pittance\negative_pittances_2.json")
    if ($LASTEXITCODE -ne 0) { throw "Command  failed with exit code $LASTEXITCODE" }
    Write-Host "`nCommand completed successfully." -ForegroundColor Green
}
finally{
    Pop-Location
}