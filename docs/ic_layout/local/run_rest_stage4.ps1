# 4단계의 남은 묶음을 차례로 이어서 돌린다 (프로세스 2개 중 하나. 창 두 개에서 -K 1 과 -K 2)
#   powershell -NoProfile -NoExit -ExecutionPolicy Bypass -File docs\ic_layout\local\run_rest_stage4.ps1 -K 1
# - 묶음마다 run_local.py 를 새로 켠다 (--until 묶음 --allow-env-change --worker K/2). 학습 설정과 계산은 바꾸지 않는다.
# - 끝난 실행은 run_local.py 가 건너뛴다. 그래서 멈춘 뒤 같은 명령으로 다시 켜면 이어서 돈다.
# - Ctrl+C 로 멈춘다. 돌던 실행 하나만 버려지고, 다시 켜면 그 실행을 처음부터 돈다.
# - run_local.py 가 0 이 아닌 코드로 끝나면 다음 묶음으로 가지 않고 멈춘다.
# - 묶음마다의 분석(--analysis-only)과 검토는 여기서 하지 않는다. 따로 한다.
# - 도는 동안 노트북과 run_local.py 를 바꾸지 않는다 (다음 묶음을 켤 때 다시 읽는다).
param(
    [Parameter(Mandatory = $true)][ValidateSet(1, 2)][int]$K,
    [string]$Out = 'C:\PINNS\pinn_ic_layout',
    [datetime]$StartAt = [datetime]::MinValue          # 주면 이 시각까지 기다렸다가 시작한다 (예: '2026-12-25 14:30')
)
$Blocks = 'ind_s2', 'ind_s3', 'ind_s4', 'nested_s0', 'nested_s1', 'nested_s2', 'nested_s3', 'nested_s4'
$py = Join-Path $PSScriptRoot '..\..\..\.venv\Scripts\python.exe'
$rl = Join-Path $PSScriptRoot 'run_local.py'

# 같은 몫을 두 번 켜지 않는다 (run_local.py 는 이것을 막지 않는다)
$mutex = New-Object System.Threading.Mutex($false, "pinn_stage4_rest_worker_$K")
try { $mine = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $mine = $true }
if (-not $mine) { Write-Host "[시작 안 함] 프로세스 $K/2 의 창이 이미 있습니다."; return }

# 창 안을 클릭해도 출력(과 학습)이 멈추지 않게, 이 창의 빠른 편집 모드를 끈다
$con = Add-Type -Name Con -Namespace PinnRest -PassThru -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int n);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint m);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint m);
'@
$stdin = $con::GetStdHandle(-10)
[uint32]$mode = 0
if ($con::GetConsoleMode($stdin, [ref]$mode)) {
    [void]$con::SetConsoleMode($stdin, [uint32](([int64]$mode -band 0xFFBF) -bor 0x80))
}

$state = '멈춤'
try {
    if ($StartAt -gt (Get-Date)) {
        $host.UI.RawUI.WindowTitle = "PINN 4단계 프로세스 $K/2 (대기 중, $($StartAt.ToString('MM-dd HH:mm')) 시작, 닫지 마세요)"
        Write-Host "[대기] $($StartAt.ToString('yyyy-MM-dd HH:mm:ss')) 에 시작합니다."
        while ((Get-Date) -lt $StartAt) { Start-Sleep -Seconds 5 }
    }
    $busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'run_local\.py' -and $_.CommandLine -match "--worker\s+$K/2" }
    if ($busy) {
        Write-Host "[시작 안 함] 프로세스 $K/2 의 학습이 이미 돌고 있습니다 (PID $($busy.ProcessId -join ', '))."
        return
    }
    $n = 0
    foreach ($b in $Blocks) {
        $n++
        $host.UI.RawUI.WindowTitle = "PINN 4단계 $b ($n/$($Blocks.Count)) 프로세스 $K/2 (학습 중, 닫지 마세요)"
        Write-Host "`n[묶음 $n/$($Blocks.Count)] $b 프로세스 $K/2  $(Get-Date -Format s)"
        & $py $rl --out $Out --until $b --allow-env-change --worker "$K/2"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "`n[멈춤] $b 종료 코드 $LASTEXITCODE. 다음 묶음으로 가지 않았습니다. 같은 명령으로 다시 켜면 이어서 돕니다."
            return
        }
    }
    $state = '모두 끝, 닫아도 됩니다'
    Write-Host "`n[모두 끝] 프로세스 $K/2  $(Get-Date -Format s)  ($($Blocks -join ', '))"
}
finally {
    $host.UI.RawUI.WindowTitle = "PINN 4단계 프로세스 $K/2 ($state)"
    $mutex.ReleaseMutex()
}
