<#
  Start Cosine.

    .\run.ps1              # start the server and open the browser
    .\run.ps1 -Port 9000   # somewhere else
    .\run.ps1 -NoBrowser   # just the server
#>
param(
  [int]$Port = 8777,
  [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

$py = (Get-Command py -ErrorAction SilentlyContinue)?.Source
if (-not $py) { $py = (Get-Command python -ErrorAction SilentlyContinue)?.Source }
if (-not $py) { throw "No Python on PATH. Install Python 3.10+ and try again." }

& $py -c "import fastembed, numpy" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "Missing dependencies. Installing fastembed + numpy..." -ForegroundColor Yellow
  & $py -m pip install --quiet fastembed numpy
}

if (-not $NoBrowser) {
  Start-Job -ScriptBlock {
    param($url)
    for ($i = 0; $i -lt 40; $i++) {
      try {
        Invoke-WebRequest -Uri "$url/api/health" -TimeoutSec 1 -UseBasicParsing | Out-Null
        Start-Process $url
        break
      } catch { Start-Sleep -Milliseconds 250 }
    }
  } -ArgumentList "http://127.0.0.1:$Port" | Out-Null
}

Write-Host ""
Write-Host "  cos θ  " -NoNewline -ForegroundColor Blue
Write-Host "Cosine — 384 dimensions, three at a time" -ForegroundColor White
Write-Host "         http://127.0.0.1:$Port" -ForegroundColor DarkGray
Write-Host ""

& $py (Join-Path $root 'backend\server.py') --port $Port
