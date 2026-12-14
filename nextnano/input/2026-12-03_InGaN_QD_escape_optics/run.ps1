param([Parameter(Mandatory=$true)][string]$Cases)
$ErrorActionPreference='Stop'
$r='\\wsl.localhost\Ubuntu\home\clann\takeuchilab\nextnano'
$id='2026-12-03_InGaN_QD_escape_optics'
$dest=Join-Path $r "output\$id"
$root='C:\Program Files\nextnano\2026_05_19\nextnano++'
$exe=Join-Path $root 'bin\nextnano++_Intel_64bit.exe'
$db=Join-Path $root 'database\database.nnp'
$lic='C:\Users\clann\Documents\nextnano\License_nnp.lic'
$base=Join-Path ([IO.Path]::GetTempPath()) ('nextnano-QD-model-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -Path $base -ItemType Directory -Force | Out-Null
"Scratch=$base"
foreach($name in $Cases.Split(',')) {
    $p=Join-Path $base "$name.nnp"
    Copy-Item -LiteralPath (Join-Path $r "input\$id\$name.nnp") -Destination $p
    $o=Join-Path $base $name
    New-Item -Path $o -ItemType Directory | Out-Null
    $threads=2
    if($name.EndsWith('_QD')){ $threads=4 }
    $a=@('--database',$db,'--license',$lic,'--threads',"$threads",'--blas_threads','1','--noautooutdir','--outputdirectory',$o,$p)
    $raw=Join-Path $base "$name.stdout"
    $err=Join-Path $base "$name.stderr"
    "Starting $name"
    $proc=Start-Process -FilePath $exe -ArgumentList (($a | ForEach-Object {'"'+$_+'"'}) -join ' ') -WindowStyle Hidden -WorkingDirectory $base -RedirectStandardOutput $raw -RedirectStandardError $err -Wait -PassThru
    $rawLines=@(Get-Content -LiteralPath $raw)+@(Get-Content -LiteralPath $err)
    $clean=@("Exit code: $($proc.ExitCode)") + @($rawLines | ForEach-Object { if($_ -match '(?i)@|fingerprint|licen[cs]e key|serial number|licensee|registered (to|user)|customer id|cpu.?hash|disk.?hash'){ '[license or contact detail removed]' } else { $_ } })
    $clean | Set-Content -LiteralPath (Join-Path $dest "$name.log") -Encoding UTF8
    "$name Exit=$($proc.ExitCode)"
    $clean | Select-Object -Last 18
    if($proc.ExitCode -ne 0){exit 1}
    $out=Join-Path $dest $name
    New-Item -Path $out -ItemType Directory -Force | Out-Null
    foreach($f in Get-ChildItem -LiteralPath $o -File -Recurse) {
       if($f.Extension -in '.lic','.log'){continue}
       $target=Join-Path $out $f.FullName.Substring($o.Length+1)
       New-Item -Path (Split-Path $target -Parent) -ItemType Directory -Force | Out-Null
       Copy-Item -LiteralPath $f.FullName -Destination $target
    }
}

