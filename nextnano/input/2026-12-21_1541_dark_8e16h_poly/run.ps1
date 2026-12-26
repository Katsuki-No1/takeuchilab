param([Parameter(Mandatory)][string]$Cases,
    [string]$Install='C:\Program Files\nextnano\2026_05_19\nextnano++',
    [string]$License=(Join-Path $env:USERPROFILE 'Documents\nextnano\License_nnp.lic'),
    [int]$Threads=3)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'monitor.ps1')
$runID=Split-Path $PSScriptRoot -Leaf
$dest=Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "output\$runID"
$exe=Join-Path $Install 'bin\nextnano++_Intel_64bit.exe'
$db=Join-Path $Install 'database\database.nnp'
$manifest=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'variants.json') -Encoding utf8 | ConvertFrom-Json
foreach($path in @($exe,$db,$License)){if(!(Test-Path -LiteralPath $path)){throw 'Missing executable, database or local license'}}
New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach($name in $Cases.Split(',')){
    $entry=if($name -eq 'bulk'){$manifest.bulk}else{$manifest.cases.$name}
    if(!$entry.sha256){throw 'Unknown case'}
    $target=Join-Path $dest $name
    if(Test-Path -LiteralPath $target){throw "Existing output $name"}
    if($name -ne 'bulk' -and !(Test-Path -LiteralPath (Join-Path $dest 'bulk_verified.json'))){throw 'Verify bulk first'}
    $base=Join-Path ([IO.Path]::GetTempPath()) ('nn1541-'+[guid]::NewGuid().ToString('N').Substring(0,10))
    $o=Join-Path $base $name
    New-Item -ItemType Directory -Path $o -Force | Out-Null
    $inputPath=Join-Path $base "$name.nnp"
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "$name.nnp") -Destination $inputPath
    if((Get-FileHash -LiteralPath $inputPath).Hash -ne $entry.sha256){throw 'Input mismatch'}
    $argv=@('--database',$db,'--license',$License,'--threads',"$Threads",'--blas_threads','1','--noautooutdir','--outputdirectory',$o,$inputPath)
    $stdout=Join-Path $base 'stdout.txt'
    $stderr=Join-Path $base 'stderr.txt'
    Write-Output "Starting $name scratch $base"
    $start=Get-Date
    $clock=[Diagnostics.Stopwatch]::StartNew()
    $proc=Start-Process -FilePath $exe -ArgumentList (($argv | ForEach-Object {'"'+$_+'"'}) -join ' ') -WindowStyle Hidden -WorkingDirectory $base -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    Watch-Solver1541 $proc (Join-Path $dest "$name.memory.csv") $clock
    $elapsed=((Get-Date)-$start).TotalSeconds
    $lines=@(Get-Content -LiteralPath $stdout)+@(Get-Content -LiteralPath $stderr)
    $clean=@("Exit code: $($proc.ExitCode)","Wall seconds: $elapsed") + @($lines | ForEach-Object { if($_ -match '(?i)@|fingerprint|licen[cs]e|serial number|registered (to|user)|customer id|cpu.?hash|disk.?hash'){ '[private line removed]' } else { $_ } })
    $clean | Set-Content -LiteralPath (Join-Path $dest "$name.log") -Encoding UTF8
    if($proc.ExitCode -ne 0 -or !(Test-Path -LiteralPath (Join-Path $o 'job_done.txt'))){
        $clean | Select-Object -Last 14
        throw "Solver failed $name"
    }
    New-Item -Path $target -ItemType Directory | Out-Null
    foreach($item in Get-ChildItem -LiteralPath $o -Force){
        if($item.Extension -notin '.log','.lic'){Copy-Item -LiteralPath $item.FullName -Destination $target -Recurse}
    }
    if((Get-FileHash -LiteralPath (Join-Path $target "$name.nnp")).Hash -ne $entry.sha256){throw 'Copy mismatch'}
    'complete' | Set-Content -LiteralPath (Join-Path $target 'copy_complete.txt')
    Write-Output "$name finished in $elapsed s"
}
