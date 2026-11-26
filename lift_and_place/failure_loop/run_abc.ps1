# One round of conditions A, B and C at matched compute (Windows; on macOS run the same commands under caffeinate).
#   cd lift_and_place;  powershell -ExecutionPolicy Bypass -File failure_loop\run_abc.ps1
# 1. demos/place_slow.npz, the base demonstrations (skipped if present)
# 2. condition B's failure log: 400 sim attempts of policy-slow (fail2sim.py --from-sim) -> real_runs/<time>-simfail
# 3. loop.py --uniform (A), on the -simfail log (B), on the real runs (C: policy weaknesses + borderline)
# Each loop.py writes runs/loop_<tag>/report.json; this script's own log is runs/abc_<time>.log.
$ErrorActionPreference = "Stop"
$uv = "uv"
if (Test-Path "C:\Users\dal932200\AppData\Roaming\Python\Python314\Scripts\uv.exe") {
    $uv = "C:\Users\dal932200\AppData\Roaming\Python\Python314\Scripts\uv.exe"
}
New-Item -ItemType Directory -Force runs | Out-Null
$log = "runs\abc_$(Get-Date -Format yyyyMMdd-HHmmss).log"

function Step($name, [string[]]$cmd) {
    "`n===== $name  ($(Get-Date -Format 'HH:mm:ss'))`n$uv $($cmd -join ' ')" | Tee-Object -FilePath $log -Append
    & $uv @cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}

if (-not (Test-Path "demos\place_slow.npz")) {
    Step "base demonstrations" @("run", "python", "robust_bc.py", "collect", "--demos", "5000")
}
Step "condition B failure log (400 sim attempts)" @("run", "python", "failure_loop/fail2sim.py", "--from-sim", "400")
$simfail = (Get-ChildItem real_runs -Directory -Filter "*-simfail" | Sort-Object Name | Select-Object -Last 1).Name
$realRuns = Get-ChildItem real_runs -Directory | Where-Object {
    $_.Name -match '^\d{8}-\d{6}$' -and (Test-Path (Join-Path $_.FullName 'trials_v2.csv')) } |
    ForEach-Object { "real_runs/$($_.Name)" }

Step "condition A (uniform)" @("run", "python", "failure_loop/loop.py", "--uniform")
Step "condition B (sim failures: $simfail)" @("run", "python", "failure_loop/loop.py", "real_runs/$simfail")
Step "condition C (real failures)" (@("run", "python", "failure_loop/loop.py") + $realRuns + @("--include-borderline"))
"`n===== done ($(Get-Date -Format 'HH:mm:ss'))" | Tee-Object -FilePath $log -Append
