#Requires -RunAsAdministrator
<#
  One-time setup of the QuoteNorth QA worker on the office PC (Windows 10/11, NVIDIA GPU).

  Before running, install: the NVIDIA driver, Git, Python 3.12 (64-bit) and Ollama.
  Then, in PowerShell opened with "Run as administrator":

      cd C:\qa-worker
      powershell -ExecutionPolicy Bypass -File deploy\windows\setup-office-pc.ps1

  It is safe to run again: each step skips what is already done.
  What it does:
    1. checks the GPU driver, Git, Python 3.12 and Ollama
    2. creates the Python environment and installs the packages (incl. GPU libraries)
    3. creates .env from .env.office-gpu.example (asks for the portal address and token)
    4. sets Ollama's speed settings (flash attention, smaller memory cache)
    5. stops Ollama's own start-at-login, so only the background task runs it
    6. creates two tasks that start with Windows, even when nobody is logged in:
       "QA Ollama" (the AI model server) and "QA Worker" (this worker), both restarting on failure
    7. stops the PC from going to sleep (when plugged in)
    8. downloads the AI model, runs "worker.py check" and starts the worker
#>

# Native programs (py, pip, ollama) report problems through exit codes, checked below. 'Continue' keeps
# Windows PowerShell from treating their normal stderr output as a fatal error.
$ErrorActionPreference = 'Continue'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $Root
$Model = 'qwen2.5:14b-instruct'

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "   OK  $text" -ForegroundColor Green }
function Warn($text) { Write-Host "   !   $text" -ForegroundColor Yellow }
function Fail($text) { Write-Host "   X   $text" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------- 1
Step '1/8  Checking installed software'
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Fail 'NVIDIA driver not found (nvidia-smi). Install it from nvidia.com/drivers, restart, then run this again.'
}
Ok ('GPU: ' + ((& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) -join '; '))

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Fail 'Git not found. Install Git for Windows from git-scm.com.' }
Ok 'Git'

if (-not (Get-Command py -ErrorAction SilentlyContinue)) { Fail 'Python not found. Install Python 3.12 (64-bit) from python.org.' }
& py -3.12 -c "import sys" 2>$null
if ($LASTEXITCODE -ne 0) { Fail 'Python 3.12 not found. Install Python 3.12 (64-bit) from python.org (not 3.13 or newer).' }
Ok 'Python 3.12'

$Ollama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
if (-not (Test-Path $Ollama)) {
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) { $Ollama = $cmd.Source } else { Fail 'Ollama not found. Install it from ollama.com/download.' }
}
Ok "Ollama: $Ollama"

# ---------------------------------------------------------------- 2
Step '2/8  Python environment and packages (a few minutes the first time)'
$Py = Join-Path $Root 'venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { & py -3.12 -m venv (Join-Path $Root 'venv'); Ok 'Created venv' } else { Ok 'venv already exists' }
& $Py -m pip install --upgrade pip --quiet
& $Py -m pip install -r requirements.txt -r requirements-gpu.txt --quiet
if ($LASTEXITCODE -ne 0) { Fail 'pip install failed - see the messages above.' }
Ok 'Packages installed'

# ---------------------------------------------------------------- 3
Step '3/8  Settings (.env)'
$EnvFile = Join-Path $Root '.env'
if (Test-Path $EnvFile) {
    Ok '.env already exists - left unchanged'
} else {
    $url = Read-Host '   Portal worker API address (e.g. https://crm.example.com/api/qa)'
    $token = Read-Host '   Worker token (QA_WORKER_TOKEN from the portal .env)'
    $text = (Get-Content (Join-Path $Root '.env.office-gpu.example') -Raw).Replace('<portal address>/api/qa', $url.Trim()).Replace('<token>', $token.Trim())
    [IO.File]::WriteAllText($EnvFile, $text, (New-Object Text.UTF8Encoding $false))
    Ok '.env created'
}

# ---------------------------------------------------------------- 4
Step '4/8  Ollama speed settings'
[Environment]::SetEnvironmentVariable('OLLAMA_FLASH_ATTENTION', '1', 'Machine')
[Environment]::SetEnvironmentVariable('OLLAMA_KV_CACHE_TYPE', 'q8_0', 'Machine')
$env:OLLAMA_FLASH_ATTENTION = '1'; $env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
Ok 'OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE=q8_0'

# ---------------------------------------------------------------- 5
Step "5/8  Turning off Ollama's own start-at-login"
$startup = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Startup\Ollama.lnk'
if (Test-Path $startup) { Rename-Item $startup 'Ollama.lnk.disabled-by-qa-setup' -Force -ErrorAction Stop; Ok 'Startup shortcut disabled' } else { Ok 'No startup shortcut' }
Get-Process -Name 'ollama app', 'ollama' -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
Ok 'Stopped running Ollama (the task below starts it again)'

# ---------------------------------------------------------------- 6
Step '6/8  Background tasks (start with Windows, no login needed)'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew

# Ollama gets its settings passed directly (instead of relying on system variables, which a task may
# only see after a restart). OLLAMA_MODELS points at this user's downloaded models, so the system
# account (option S below) uses the same models instead of downloading them again.
$ModelsDir = Join-Path $env:USERPROFILE '.ollama\models'
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
$ollamaArgs = "/c set `"OLLAMA_MODELS=$ModelsDir`" && set `"OLLAMA_FLASH_ATTENTION=1`" && set `"OLLAMA_KV_CACHE_TYPE=q8_0`" && `"$Ollama`" serve"
$ollamaAction = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument $ollamaArgs
$ollamaTrigger = New-ScheduledTaskTrigger -AtStartup
$workerAction = New-ScheduledTaskAction -Execute $Py -Argument 'worker.py' -WorkingDirectory $Root
$workerTrigger = New-ScheduledTaskTrigger -AtStartup
$workerTrigger.Delay = 'PT1M'   # give Ollama a minute to start first

function Register-QaTasks([hashtable]$who) {
    Register-ScheduledTask -TaskName 'QA Ollama' -Action $ollamaAction -Trigger $ollamaTrigger -Settings $settings @who -Force -ErrorAction Stop | Out-Null
    Register-ScheduledTask -TaskName 'QA Worker' -Action $workerAction -Trigger $workerTrigger -Settings $settings @who -Force -ErrorAction Stop | Out-Null
}

$user = "$env:USERDOMAIN\$env:USERNAME"
Write-Host "   The tasks can run as $user (needs this user's real Windows PASSWORD - not the PIN;"
Write-Host "   for a Microsoft account it is the Microsoft account password), or as the built-in"
Write-Host "   SYSTEM account (no password needed)."
$done = $false
foreach ($attempt in 1..3) {
    $choice = Read-Host "   [P] enter the password for $user   [S] use the SYSTEM account   (P/S)"
    if ($choice -match '^[sS]') {
        $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
        try { Register-QaTasks @{ Principal = $principal }; $done = $true } catch { Fail "Could not create the tasks: $($_.Exception.Message)" }
        # The worker as SYSTEM keeps its Whisper model cache in this folder instead of a user profile.
        $envText = Get-Content $EnvFile -Raw
        if ($envText -notmatch '(?m)^HF_HOME=') {
            Add-Content -Path $EnvFile -Value "`r`n# Whisper model cache (the worker runs as SYSTEM)`r`nHF_HOME=$Root\.hf-cache" -Encoding ASCII
        }
        Ok 'Tasks "QA Ollama" and "QA Worker" run as SYSTEM'
        break
    }
    $cred = Get-Credential -UserName $user -Message "Windows password for $user (not the PIN)"
    if (-not $cred) { continue }
    try {
        Register-QaTasks @{ User = $user; Password = $cred.GetNetworkCredential().Password; RunLevel = 'Highest' }
        $done = $true
        Ok "Tasks `"QA Ollama`" and `"QA Worker`" run as $user"
        break
    } catch {
        Warn "Windows rejected that password ($($_.Exception.Message)). Try again, or choose S."
    }
}
if (-not $done) { Fail 'Tasks not created. Run the script again when you have the password, or choose S.' }
Ok 'Worker log: logs\worker.log'

# ---------------------------------------------------------------- 7
Step '7/8  Power: never sleep when plugged in'
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change disk-timeout-ac 0
Ok 'Sleep, hibernate and disk sleep turned off (screen can still turn off)'

# ---------------------------------------------------------------- 8
Step "8/8  AI model, check and start"
Start-ScheduledTask -TaskName 'QA Ollama'
$ready = $false
foreach ($i in 1..30) {
    try { Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; $ready = $true; break } catch { Start-Sleep -Seconds 2 }
}
if (-not $ready) { Fail 'Ollama did not start. Open Task Scheduler, run "QA Ollama" and look at its Last Run Result.' }
Ok 'Ollama is running'

& $Ollama pull $Model
if ($LASTEXITCODE -ne 0) { Fail "Could not download $Model." }
Ok "Model $Model"

& $Py worker.py check
if ($LASTEXITCODE -ne 0) {
    Warn 'The check found a problem (see above). Fix .env, then run:  venv\Scripts\python worker.py check'
    Warn 'The worker task was NOT started.'
    exit 1
}

Start-ScheduledTask -TaskName 'QA Worker'
Ok 'Worker started'

Write-Host "`nDone. The worker now starts by itself whenever this PC starts." -ForegroundColor Green
Write-Host 'Log:      C:\qa-worker\logs\worker.log   (Get-Content logs\worker.log -Wait  to watch it live)'
Write-Host 'Stop:     Stop-ScheduledTask "QA Worker"      Start: Start-ScheduledTask "QA Worker"'
Write-Host 'Update:   git pull, then  Stop-ScheduledTask "QA Worker"; Start-ScheduledTask "QA Worker"'
Write-Host 'Restart the PC once so Ollama picks up its speed settings everywhere.'
