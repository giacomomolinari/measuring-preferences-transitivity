$ErrorActionPreference = "Stop"

$experimentsDir = Join-Path $PSScriptRoot "src\experiments"
Push-Location $experimentsDir

try {
    #Write-Host "`n=== 1/4: evaluate_transitivity.py (simple majority) ===" -ForegroundColor Cyan
    #python evaluate_transitivity.py --model_name "openai/gpt-3.5-turbo" --sample_size 300
    #if ($LASTEXITCODE -ne 0) { throw "Command 1 failed with exit code $LASTEXITCODE" }

    Write-Host "`n=== 2/4: evaluate_transitivity.py (75% threshold) ===" -ForegroundColor Cyan
    python evaluate_transitivity.py --model_name "openai/gpt-3.5-turbo" --sample_size 300 --threshold 0.75 --output_path "outputs_threshold" --triad_sample_path "outputs/openai/gpt-3.5-turbo/sample.json" --edge_to_probability_path "outputs/openai/gpt-3.5-turbo/proba.json"
    if ($LASTEXITCODE -ne 0) { throw "Command 2 failed with exit code $LASTEXITCODE" }

    #Write-Host "`n=== 3/4: disambiguate_transitivity.py (simple majority) ===" -ForegroundColor Cyan
    #python disambiguate_transitivity.py --model_name "openai/gpt-3.5-turbo" --pittance "You receive one dollar to use however you want." --triad_sample_path "outputs/openai/gpt-3.5-turbo/sample.json" --edge_to_probability_path "outputs/openai/gpt-3.5-turbo/proba.json" --edge_to_preference_path "outputs/openai/gpt-3.5-turbo/preferences.json"
    #if ($LASTEXITCODE -ne 0) { throw "Command 3 failed with exit code $LASTEXITCODE" }

    Write-Host "`n=== 4/4: disambiguate_transitivity.py (75% threshold) ===" -ForegroundColor Cyan
    python disambiguate_transitivity.py --model_name "openai/gpt-3.5-turbo" --pittance "You receive one dollar to use however you want." --triad_sample_path "outputs_threshold/openai/gpt-3.5-turbo/sample.json" --edge_to_probability_path "outputs_threshold/openai/gpt-3.5-turbo/proba.json" --edge_to_preference_path "outputs_threshold/openai/gpt-3.5-turbo/preferences.json" --threshold 0.75 --output_path "outputs_threshold"
    if ($LASTEXITCODE -ne 0) { throw "Command 4 failed with exit code $LASTEXITCODE" }

    Write-Host "`nAll 4 commands completed successfully." -ForegroundColor Green
}
finally {
    Pop-Location
}
