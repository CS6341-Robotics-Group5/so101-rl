# One overnight round of condition C after a day of real attempts (Windows): bring the day's logs into the training
# format, retrain C on the real failures, and score the new copies against the policy in use.
#   cd lift_and_place
#   powershell -ExecutionPolicy Bypass -File failure_loop\overnight.ps1                 # the day 20261207
#   powershell -ExecutionPolicy Bypass -File failure_loop\overnight.ps1 -DryRun         # print the steps only
# Steps (log: runs\overnight_<time>.log):
# 1. relabel.py --write on the day's folders (trials_v2.csv)
# 2. replay.py on the day's folders that ran -Policy (sim replays, so the triage can sort the failures)
# 3. loop.py on every real folder with trials_v2.csv: policy weaknesses + borderline, mix 0.5, judged against
#    -Policy (as round 4, 2026-12-03 night), one copy per seed (5 by default: best-of-3 was seed luck, ledger 12-04)
# 4. compare.py: policy-slow, -Policy and the new copies on the same sim scenes (runs\compare_<time>.json)
# Install a copy only if it beats -Policy where it matters (tip_test_check, tip_real_check), then the arm decides.
# Keeps the computer awake while it runs (SetThreadExecutionState, released when the script ends).
param([string]$Day = "20261207", [string]$Policy = "policy-C-r2", [int[]]$Seeds = @(0, 1, 2, 3, 4),
      [string]$Python = "D:\Sim2Real2Sim Failure log and recovery\gpu-venv\Scripts\python.exe", [switch]$DryRun)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force runs | Out-Null
$log = "runs\overnight_$(Get-Date -Format yyyyMMdd-HHmmss).log"
$env:PYTHONUNBUFFERED = "1"

function Step($name, [string[]]$cmd) {
    "`n===== $name  ($(Get-Date -Format 'HH:mm:ss'))`n$Python $($cmd -join ' ')" | Tee-Object -FilePath $log -Append
    if ($DryRun) { return }
    $ErrorActionPreference = "Continue"          # stderr (warnings) is not a failure; the exit code is
    & $Python @cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "$name failed (exit $code)" }
}

if (-not $DryRun) {                              # stay awake (system, not display) until this process ends
    Add-Type -Namespace Win32 -Name Power -MemberDefinition `
        '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    [void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
}

$dayRuns = Get-ChildItem real_runs -Directory | Where-Object { $_.Name -match "^$Day-\d{6}$" }
Step "1. relabel $Day" @("failure_loop/relabel.py", "real_runs/$Day-*", "--write")

$ran = $dayRuns | Where-Object { Select-String -Quiet -SimpleMatch "policy=$Policy;" (Join-Path $_.FullName "trials.csv") -ErrorAction SilentlyContinue } |
       ForEach-Object { "real_runs/$($_.Name)" }
if ($ran) { Step "2. replay $($ran.Count) folders of $Day ($Policy)" (@("failure_loop/replay.py") + $ran) }

$realRuns = Get-ChildItem real_runs -Directory | Where-Object {
    $_.Name -match '^\d{8}-\d{6}$' -and ((Test-Path (Join-Path $_.FullName 'trials_v2.csv')) -or
                                         ($DryRun -and $_.Name -like "$Day-*")) } |   # dry run: step 1 not run
    ForEach-Object { "real_runs/$($_.Name)" }
$seedArgs = @("--seeds") + ($Seeds | ForEach-Object { "$_" })
$before = @(Get-ChildItem runs -Directory -Filter "loop_*" | ForEach-Object Name)
Step "3. retrain C on $($realRuns.Count) real folders" (@("failure_loop/loop.py") + $realRuns +
     @("--include-borderline", "--mix", "0.5", "--policy", $Policy) + $seedArgs)

$new = if ($DryRun) { "loop_<new>" } else {
    Get-ChildItem runs -Directory -Filter "loop_*" | Where-Object { $before -notcontains $_.Name } |
    Sort-Object Name | Select-Object -Last 1 -ExpandProperty Name }
$copies = if ($DryRun) { @("runs/robustbc_loop_<new>_s0_<time>", "...") } else {
    Get-ChildItem runs -Directory -Filter "robustbc_$($new)_s*" | ForEach-Object { "runs/$($_.Name)" } }
Step "4. compare policy-slow, $Policy and $($copies.Count) new copies" (@("failure_loop/compare.py", "--policies",
     "policy-slow", $Policy) + $copies)
"`n===== done ($(Get-Date -Format 'HH:mm:ss')); new round: runs\$new" | Tee-Object -FilePath $log -Append
