$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $projectRoot

# IIS is the only public entry point; Waitress remains on this server's loopback.
$env:TRUST_IIS_PROXY = '1'
$env:SESSION_COOKIE_SECURE = '1'
$env:FLASK_DEBUG = '0'
$env:AI_MODE = 'offline'
$env:AI_BILLING_READY = '0'

& (Join-Path $projectRoot 'venv\Scripts\waitress-serve.exe') --listen=127.0.0.1:5001 --threads=8 app:app
