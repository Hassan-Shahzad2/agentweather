# Scans the project for any value stored in .env.
# Run it before every commit. It prints file paths only, never the secret itself.
# Usage (from the project root):  .\scripts\check_secrets.ps1

$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root ".env"

if (-not (Test-Path $envFile)) {
    Write-Host "No .env file found, nothing to check."
    exit 0
}

# Every non-empty value from .env (at least 8 characters, to avoid false matches).
$values = Get-Content $envFile |
    Where-Object { $_ -match '^[A-Za-z_][A-Za-z0-9_]*=.+' } |
    ForEach-Object { ($_ -split '=', 2)[1].Trim() } |
    Where-Object { $_.Length -ge 8 }

if (-not $values) {
    Write-Host "No values in .env to check."
    exit 0
}

# All project files except .env itself, the virtual environment and git's internal folder.
$files = Get-ChildItem -Path $root -Recurse -File -Force |
    Where-Object { $_.FullName -notmatch '\\(\.venv|\.git)\\' -and $_.Name -ne '.env' }

$hits = $files | Select-String -SimpleMatch -Pattern $values -List

if ($hits) {
    Write-Host "SECRET FOUND - do not commit. Files:" -ForegroundColor Red
    $hits | ForEach-Object { Write-Host "  $($_.Path)" }
    exit 1
}

Write-Host "Clean: no .env value found in any project file." -ForegroundColor Green
