param([Parameter(Mandatory=$true)][string]$Cases,[int]$Threads=2)
$ErrorActionPreference = 'Stop'
$baseIn = '\\wsl.localhost\Ubuntu\home\clann\takeuchilab\nextnano'
$id = '2026-12-06_1541_QD_In_sensitivity'
$inDir = Join-Path $baseIn "input\$id"
$outDir = Join-Path $baseIn "output\$id"
$root = 'C:\Program Files\nextnano\2026_05_19\nextnano++'
$exe = Join-Path $root 'bin\nextnano++_Intel_64bit.exe'
$db = Join-Path $root 'database\database.nnp'
$lic = 'C:\Users\clann\Documents\nextnano\License_nnp.lic'
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('nextnano-deep-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -Path $scratch,$outDir -ItemType Directory -Force | Out-Null
foreach ($name in $Cases.Split(',')) {
    $localInput = Join-Path $scratch "$name.nnp"
    Copy-Item -LiteralPath (Join-Path $inDir "$name.nnp") -Destination $localInput
    $localOut = Join-Path $scratch $name
    New-Item -Path $localOut -ItemType Directory | Out-Null
    $stdout = Join-Path $scratch "$name.stdout"
    $stderr = Join-Path $scratch "$name.stderr"
    $argsList = @('--database',$db,'--license',$lic,'--threads',"$Threads",'--blas_threads','1','--noautooutdir','--outputdirectory',$localOut,$localInput)
    Write-Output "Starting $name"
    $solver = Start-Process -FilePath $exe -ArgumentList (($argsList | ForEach-Object { '"' + $_ + '"' }) -join ' ') -WindowStyle Hidden -WorkingDirectory $scratch -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    $log = @("Exit code: $($solver.ExitCode)") + @((Get-Content -LiteralPath $stdout) + (Get-Content -LiteralPath $stderr) | ForEach-Object {
        if ($_ -match '(?i)@|fingerprint|licen[cs]e key|serial number|--license|licensee|registered (to|user)|customer id|cpu.?hash|disk.?hash') {'[license or contact detail removed]'} else {$_}
    })
    $log | Set-Content -LiteralPath (Join-Path $outDir "$name.log") -Encoding utf8
    if ($solver.ExitCode -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $localOut 'job_done.txt'))) {
        $log | Select-Object -Last 22
        throw "nextnano did not complete $name"
    }
    $destination = Join-Path $outDir $name
    New-Item -Path $destination -ItemType Directory -Force | Out-Null
    foreach ($file in Get-ChildItem -LiteralPath $localOut -File -Recurse) {
        if ($file.Extension -in '.lic','.log') { continue }
        $target = Join-Path $destination $file.FullName.Substring($localOut.Length+1)
        New-Item -Path (Split-Path -Parent $target) -ItemType Directory -Force | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $target
    }
    $log | Where-Object { $_ -match 'FINISHED CALCULATION|Total Time' }
}


