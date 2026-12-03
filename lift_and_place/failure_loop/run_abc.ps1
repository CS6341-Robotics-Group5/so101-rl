# One round of conditions A, B and C at matched compute (Windows; on macOS run the same commands under caffeinate).
#   cd lift_and_place;  powershell -ExecutionPolicy Bypass -File failure_loop\run_abc.ps1 [-Python PATH]
# 1. demos/place_slow.npz, the base demonstrations (skipped if present)
# 2. condition B's failure log: 400 sim attempts of policy-slow (fail2sim.py --from-sim) -> real_runs/<time>-simfail
#    (skipped if a -simfail folder is there: the latest one is used)
# 3. loop.py --uniform (A), on the -simfail log (B), on the real runs (C: policy weaknesses + borderline)
# Each loop.py writes runs/loop_<tag>/report.json; this script's own log is runs/abc_<time>.log.
# -Python: a python.exe with the project installed, e.g. one with a CUDA build of PyTorch (robust_bc.copy then trains
# on the GPU: 2026-11-26, a copy took 21 min on an RTX 5080 laptop GPU vs 136 min on the CPU). Default: `uv run python`.
# -Mix: share of B's and C's extra scenes that are failure variations, the rest random (loop.py --mix; 1 = round 1).
param([string]$Python = "", [double]$Mix = 1.0)
$ErrorActionPreference = "Stop"
$uv = "uv"
if (Test-Path "C:\Users\dal932200\AppData\Roaming\Python\Python314\Scripts\uv.exe") {
    $uv = "C:\Users\dal932200\AppData\Roaming\Python\Python314\Scripts\uv.exe"
}
$exe, $prefix = if ($Python) { $Python, @() } else { $uv, @("run", "python") }
New-Item -ItemType Directory -Force runs | Out-Null
$log = "runs\abc_$(Get-Date -Format yyyyMMdd-HHmmss).log"
$env:PYTHONUNBUFFERED = "1"                      # progress lines reach the log as they happen

function Step($name, [string[]]$cmd) {
    $full = $prefix + $cmd
    "`n===== $name  ($(Get-Date -Format 'HH:mm:ss'))`n$exe $($full -join ' ')" | Tee-Object -FilePath $log -Append
    $ErrorActionPreference = "Continue"          # stderr (warnings) is not a failure; the exit code is
    & $exe @full 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "$name failed (exit $code)" }
}

if (-not (Test-Path "demos\place_slow.npz")) {
    Step "base demonstrations" @("robust_bc.py", "collect", "--demos", "5000")
}
$simfail = (Get-ChildItem real_runs -Directory -Filter "*-simfail" -ErrorAction SilentlyContinue | Sort-Object Name |
            Select-Object -Last 1).Name
if (-not $simfail) {
    Step "condition B failure log (400 sim attempts)" @("failure_loop/fail2sim.py", "--from-sim", "400")
    $simfail = (Get-ChildItem real_runs -Directory -Filter "*-simfail" | Sort-Object Name | Select-Object -Last 1).Name
}
$realRuns = Get-ChildItem real_runs -Directory | Where-Object {
    $_.Name -match '^\d{8}-\d{6}$' -and (Test-Path (Join-Path $_.FullName 'trials_v2.csv')) } |
    ForEach-Object { "real_runs/$($_.Name)" }

Step "condition A (uniform)" @("failure_loop/loop.py", "--uniform")
$mixArgs = @("--mix", [string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0}", $Mix))
Step "condition B (sim failures: $simfail)" (@("failure_loop/loop.py", "real_runs/$simfail") + $mixArgs)
Step "condition C (real failures)" (@("failure_loop/loop.py") + $realRuns + @("--include-borderline") + $mixArgs)
"`n===== done ($(Get-Date -Format 'HH:mm:ss'))" | Tee-Object -FilePath $log -Append
