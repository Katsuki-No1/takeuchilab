param([Parameter(Mandatory)][string]$Cases,
    [string]$Install='C:\Program Files\nextnano\2026_05_19\nextnano++',
    [string]$License=(Join-Path $env:USERPROFILE 'Documents\nextnano\License_nnp.lic'),
    [ValidateRange(1,256)][int]$Threads=3,
    [string]$Python='python',
    [ValidateRange(1,1024)][int]$HeadroomGiB=16)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'monitor.ps1')
function Invoke-Validation1541 {
    param([string]$Model,[string]$Stage)
    & $Python (Join-Path $PSScriptRoot 'evaluate.py') --model $Model --stage $Stage
    if ($LASTEXITCODE -ne 0) { throw "STOP at $Model $Stage" }
}
$runID=Split-Path $PSScriptRoot -Leaf
$dest=Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "output\$runID"
$exe=Join-Path $Install 'bin\nextnano++_Intel_64bit.exe'
$db=Join-Path $Install 'database\database.nnp'
$manifest=Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'variants.json') -Encoding utf8 | ConvertFrom-Json
foreach($path in @($exe,$db,$License)){if(!(Test-Path -LiteralPath $path)){throw 'Missing executable, database or local license'}}
New-Item -ItemType Directory -Force -Path $dest | Out-Null
foreach($name in $Cases.Split(',')){
    $entry=if($name -eq 'bulk'){$manifest.bulk}else{$manifest.cases.$name}
    if(!$entry.sha256 -or ($name -cne 'bulk' -and $manifest.cases.PSObject.Properties.Name -cnotcontains $name)){throw 'Unknown case'}
    $target=Join-Path $dest $name
    if(Test-Path -LiteralPath $target){throw "Existing output $name"}
    if ($name -ne 'bulk') {
        & $Python (Join-Path $PSScriptRoot 'check_bulk.py')
        if ($LASTEXITCODE -ne 0) { throw 'Verify bulk first' }
    }
    if ($name -match '^(full|fine)' -or $entry.coarse -eq $false) {
        switch -CaseSensitive ($name) {
            'full32'     { Invoke-Validation1541 'pin' 'pilot' }
            'full50'     { Invoke-Validation1541 'pin' 'first' }
            'fineTrap40' { Invoke-Validation1541 'trap' 'pilot' }
            'fineTrap50' { Invoke-Validation1541 'trap' 'first' }
            default      { throw 'Unregistered fine input' }
        }
        $ram=[WinRam1541]::Read()
        if ($ram[0] -lt ($HeadroomGiB*1GB) -or $ram[1] -lt ($HeadroomGiB*1GB)) {
            throw "STOP: available RAM or commit headroom below $HeadroomGiB GiB"
        }
        $scratch=[IO.DriveInfo]::new([IO.Path]::GetPathRoot([IO.Path]::GetTempPath()))
        if ($scratch.AvailableFreeSpace -lt 4GB) {throw 'STOP: temp disk below 4 GiB'}
        & $Python -c "import shutil,sys; sys.exit(int(shutil.disk_usage(sys.argv[1]).free < 4*1024**3))" $dest
        if ($LASTEXITCODE -ne 0) { throw 'STOP: output disk below 4 GiB or unavailable' }
    }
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
    $processHandle = $proc.Handle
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
    if ($base -like '*nn1541-??????????') { Remove-Item -LiteralPath $base -Recurse -Force }
    if ($name -eq 'bulk') {
        & $Python (Join-Path $PSScriptRoot 'check_bulk.py')
        if ($LASTEXITCODE -ne 0) { throw 'Bulk validation failed' }
    }
    if ($name -eq 'full32') { Invoke-Validation1541 'pin' 'first' }
    if ($name -eq 'full50') { Invoke-Validation1541 'pin' 'final' }
    if ($name -eq 'fineTrap40') { Invoke-Validation1541 'trap' 'first' }
    if ($name -eq 'fineTrap50') { Invoke-Validation1541 'trap' 'final' }
}
