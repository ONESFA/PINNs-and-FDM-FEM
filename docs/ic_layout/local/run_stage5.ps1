# 5단계(배치 유형 실험)를 학습 seed 하나씩 돌린다 (프로세스 2개 중 하나. 창 두 개에서 -K 1 과 -K 2)
#   powershell -NoProfile -NoExit -ExecutionPolicy Bypass -File docs\ic_layout\local\run_stage5.ps1 -K 1 -Seed 0
# - 묶음 하나 = 학습 seed 하나 (센서 8, 12, 24개 x 유형 3 x 배치 10 x Model A/B = 새 실행 180회). 무작위 배치는 4단계의 실행을 쓴다.
# - 묶음이 끝나면 멈춘다. -Then 을 주면 이어서 그 seed 로 넘어간다 (예: -Seed 3 -Then 4. 2027-01-01 에 더함).
#   앞 묶음의 실행이 다른 창의 몫까지 모두 results.csv 에 있을 때만 넘어간다. 오류로 끝난 실행은 세지 않는다.
# - 끝난 실행은 run_local.py 가 건너뛴다. 그래서 멈춘 뒤 같은 명령으로 다시 켜면 이어서 돈다.
# - Ctrl+C 로 멈춘다. 돌던 실행 하나만 버려지고, 다시 켜면 그 실행을 처음부터 돈다.
# - 도는 동안 노트북과 run_local.py 를 바꾸지 않는다.
param(
    [Parameter(Mandatory = $true)][ValidateSet(1, 2)][int]$K,
    [Parameter(Mandatory = $true)][ValidateRange(0, 4)][int]$Seed,
    [ValidatePattern('^([0-4](,[0-4])*)?$')][string]$Then = '',   # 이어서 돌 seed (예: '4' 또는 '3,4')
    [string]$Out = 'C:\PINNS\pinn_ic_layout',
    [string]$Counts = '8,12,24',
    [datetime]$StartAt = [datetime]::MinValue          # 주면 이 시각까지 기다렸다가 시작한다 (예: '2026-12-29 14:30')
)
$py = Join-Path $PSScriptRoot '..\..\..\.venv\Scripts\python.exe'
$rl = Join-Path $PSScriptRoot 'run_local.py'

# 같은 몫을 두 번 켜지 않는다 (run_local.py 는 이것을 막지 않는다)
$mutex = New-Object System.Threading.Mutex($false, "pinn_stage5_worker_$K")
try { $mine = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $mine = $true }
if (-not $mine) { Write-Host "[시작 안 함] 5단계 프로세스 $K/2 의 창이 이미 있습니다."; return }

# 창 안을 클릭해도 출력(과 학습)이 멈추지 않게, 이 창의 빠른 편집 모드를 끈다
$con = Add-Type -Name Con -Namespace PinnStage5 -PassThru -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int n);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint m);
'@
$stdin = $con::GetStdHandle(-10)
[uint32]$mode = 0
if ($con::GetConsoleMode($stdin, [ref]$mode)) {
    [void]$con::SetConsoleMode($stdin, [uint32](([int64]$mode -band 0xFFBF) -bor 0x80))
}

# 묶음의 새 실행 가운데 results.csv 에 있는 수. 학습 쪽의 쓰기를 막지 않게 공유 읽기로 연다. 읽지 못하면 -1
function Get-Done([int]$Bundle) {
    try {
        $fs = [System.IO.File]::Open((Join-Path $Out 'results.csv'), 'Open', 'Read', 'ReadWrite')
        $sr = New-Object System.IO.StreamReader($fs)
        try { $text = $sr.ReadToEnd() } finally { $sr.Close() }
        $rows = $text | ConvertFrom-Csv | Where-Object {
            $_.training_seed -eq "$Bundle" -and $_.layout_type -in 'uniform', 'clustered', 'boundary' -and
            $_.sensor_count -in ($Counts -split ',') -and $_.budget -eq 'full_lr1e-4' -and $_.convergence_status -notlike 'error*'
        }
        return @($rows | ForEach-Object { $_.experiment_id } | Sort-Object -Unique).Count
    } catch { return -1 }
}

$seeds = @($Seed) + @($Then -split ',' | Where-Object { $_ } | ForEach-Object { [int]$_ })
$need = 60 * @($Counts -split ',').Count                  # 유형 3 x 배치 10 x 모델 2
$cur = $Seed
$state = '멈춤'
try {
    if ($StartAt -gt (Get-Date)) {
        $host.UI.RawUI.WindowTitle = "PINN 5단계 seed $Seed 프로세스 $K/2 (대기 중, $($StartAt.ToString('MM-dd HH:mm')) 시작, 닫지 마세요)"
        Write-Host "[대기] $($StartAt.ToString('yyyy-MM-dd HH:mm:ss')) 에 시작합니다."
        while ((Get-Date) -lt $StartAt) { Start-Sleep -Seconds 5 }
    }
    foreach ($cur in $seeds) {
        $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -match 'run_local\.py' -and $_.CommandLine -match "--worker\s+$K/2" }
        if ($busy) {
            Write-Host "[시작 안 함] 프로세스 $K/2 의 학습이 이미 돌고 있습니다 (PID $($busy.ProcessId -join ', '))."
            return
        }
        $host.UI.RawUI.WindowTitle = "PINN 5단계 seed $cur 프로세스 $K/2 (학습 중, 닫지 마세요)"
        Write-Host "`n[묶음] 5단계 센서 $Counts 개, 학습 seed $cur, 프로세스 $K/2  $(Get-Date -Format s)"
        & $py $rl --out $Out --stage5 $Counts --seeds $cur --worker "$K/2"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "`n[멈춤] seed $cur 종료 코드 $LASTEXITCODE. 같은 명령으로 다시 켜면 이어서 돕니다."
            return
        }
        Write-Host "`n[묶음 끝] seed $cur 프로세스 $K/2  $(Get-Date -Format s)"
        if ($cur -eq $seeds[-1]) { break }
        $host.UI.RawUI.WindowTitle = "PINN 5단계 seed $cur 프로세스 $K/2 (다른 창을 기다리는 중, 닫지 마세요)"
        Write-Host "[기다림] 이 묶음의 실행 ${need}회가 모두 끝나면 다음 seed 로 넘어갑니다."
        while (($done = Get-Done $cur) -lt $need) { Start-Sleep -Seconds 20 }
        Write-Host "[확인] seed $cur 의 실행 $done/${need}회가 결과 표에 있습니다. 다음 seed 로 넘어갑니다."
    }
    $state = '끝, 닫아도 됩니다'
}
finally {
    $host.UI.RawUI.WindowTitle = "PINN 5단계 seed $cur 프로세스 $K/2 ($state)"
    $mutex.ReleaseMutex()
}
