param(
  [string]$SourceRoot = ".",
  [Parameter(Mandatory = $true)]
  [string]$OutputDir
)

$ErrorActionPreference = "Stop"

$source = (Resolve-Path -LiteralPath $SourceRoot).Path
if (Test-Path -LiteralPath $OutputDir) {
  throw "OutputDir already exists: $OutputDir. Choose a new directory to avoid overwriting files."
}

New-Item -ItemType Directory -Path $OutputDir | Out-Null
$output = (Resolve-Path -LiteralPath $OutputDir).Path

$includeDirs = @(
  "pandora_rag",
  "analysis_tools",
  "repro",
  "results",
  "scripts"
)

$includeFiles = @(
  ".env.example",
  "LICENSE",
  "NOTICE",
  "README.md",
  "REPRODUCIBILITY.md",
  "requirements.txt",
  "SUBMISSION_BUNDLE_AUDIT.md",
  "THIRD_PARTY.md"
)

foreach ($dir in $includeDirs) {
  $src = Join-Path $source $dir
  if (Test-Path -LiteralPath $src) {
    Copy-Item -LiteralPath $src -Destination $output -Recurse
  }
}

foreach ($file in $includeFiles) {
  $src = Join-Path $source $file
  if (Test-Path -LiteralPath $src) {
    Copy-Item -LiteralPath $src -Destination $output
  }
}

$forbidden = @(
  "baselines\stop_rag_pandora",
  "baselines",
  ".env"
)

foreach ($rel in $forbidden) {
  $path = Join-Path $output $rel
  if (Test-Path -LiteralPath $path) {
    throw "Forbidden path was copied into the public bundle: $rel"
  }
}

$forbiddenDirNames = @("__pycache__", ".pytest_cache")
$badDirs = Get-ChildItem -LiteralPath $output -Recurse -Force -Directory |
  Where-Object { $forbiddenDirNames -contains $_.Name }
if ($badDirs) {
  $badList = ($badDirs | ForEach-Object { $_.FullName }) -join "; "
  throw "Forbidden cache directories were copied into the public bundle: $badList"
}

$badEnvFiles = Get-ChildItem -LiteralPath $output -Recurse -Force -File |
  Where-Object { $_.Name -eq ".env" }
if ($badEnvFiles) {
  $badList = ($badEnvFiles | ForEach-Object { $_.FullName }) -join "; "
  throw "Forbidden .env files were copied into the public bundle: $badList"
}

Write-Host "Public bundle staged at $output"
