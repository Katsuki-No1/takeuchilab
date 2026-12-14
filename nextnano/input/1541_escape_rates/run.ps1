param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$RunId,
    [Parameter(Mandatory = $true)][string[]]$Cases,
    [ValidateRange(1, 256)][int]$Threads = 2,
    [string]$Installation = 'C:\Program Files\nextnano\2026_05_19\nextnano++',
    [string]$License = (Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'nextnano\License_nnp.lic')
)

$ErrorActionPreference = 'Stop'
$nextnano = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$inputDirectory = Join-Path $nextnano "input\$RunId"
$outputDirectory = Join-Path $nextnano "output\$RunId"
$exe = Join-Path $Installation 'bin\nextnano++_Intel_64bit.exe'
$database = Join-Path $Installation 'database\database.nnp'
$record = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $inputDirectory 'variants.json') | ConvertFrom-Json
foreach ($required in @($exe, $database, $License)) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) {
        throw 'The executable, database or license file is missing. Check the supplied paths.'
    }
}
foreach ($name in $Cases) {
    if ($name -notmatch '^1541_Al(00|10|20)_[A-Za-z0-9+.-]+K$' -or
        $null -eq $record.cases.PSObject.Properties[$name]) {
        throw "Unknown case: $name"
    }
    $caseInput = Join-Path $inputDirectory "$name.nnp"
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $caseInput).Hash -ne $record.cases.$name.sha256) {
        throw "Input SHA-256 changed for $name"
    }
    if (Test-Path -LiteralPath (Join-Path $outputDirectory $name)) {
        throw "Output already exists for $name"
    }
}
if (@($Cases | Select-Object -Unique).Count -ne $Cases.Count) { throw 'Duplicate case selection.' }
New-Item -Path $outputDirectory -ItemType Directory -Force | Out-Null
foreach ($name in $Cases) {
    $scratch = Join-Path ([IO.Path]::GetTempPath()) ("nextnano-1541-" + [guid]::NewGuid().ToString('N'))
    New-Item -Path $scratch -ItemType Directory | Out-Null
    $resolvedScratch = (Resolve-Path -LiteralPath $scratch).Path
    $tempRoot = (Resolve-Path -LiteralPath ([IO.Path]::GetTempPath())).Path.TrimEnd('\')
    if ((Split-Path -Parent $resolvedScratch).TrimEnd('\') -ine $tempRoot) {
        throw 'Scratch directory is not an immediate child of the temporary directory.'
    }
    try {
        $localInput = Join-Path $scratch "$name.nnp"
        Copy-Item -LiteralPath (Join-Path $inputDirectory "$name.nnp") -Destination $localInput
        $localOut = Join-Path $scratch $name
        New-Item -Path $localOut -ItemType Directory | Out-Null
        $stdout = Join-Path $scratch 'stdout.txt'
        $stderr = Join-Path $scratch 'stderr.txt'
        $solverArgs = @('--database', $database, '--license', $License, '--threads', "$Threads",
                       '--blas_threads', '1', '--noautooutdir', '--outputdirectory', $localOut,
                       $localInput)
        $arguments = ($solverArgs | ForEach-Object {
            if ($_ -match '"') { throw 'A nextnano argument contains a quote.' }
            '"' + $_ + '"'
        }) -join ' '
        $process = @{
            FilePath = $exe; ArgumentList = $arguments; WorkingDirectory = $scratch
            RedirectStandardOutput = $stdout; RedirectStandardError = $stderr
            PassThru = $true; Wait = $true; WindowStyle = 'Hidden'
        }
        $solver = Start-Process @process
        $log = @("Exit code: $($solver.ExitCode)") + @(Get-Content -LiteralPath $stdout,$stderr | ForEach-Object {
            if ($_ -match '(?i)@|fingerprint|licen[cs]e key|serial number|--license|licensee|registered (to|user)|customer id|cpu.?hash|disk.?hash') {
                '[license or contact detail removed]'
            } else {
                $_
            }
        })
        $log | Set-Content -LiteralPath (Join-Path $outputDirectory "$name.log") -Encoding UTF8
        if ($solver.ExitCode -ne 0 -or !(Test-Path -LiteralPath (Join-Path $localOut 'job_done.txt'))) {
            throw "nextnano failed for $name. See the saved log."
        }
        Copy-Item -LiteralPath $localInput -Destination (Join-Path $localOut "$name.nnp") -Force
        $destination = Join-Path $outputDirectory $name
        if (Test-Path -LiteralPath $destination) { throw "Output already exists for $name" }
        New-Item -Path $destination -ItemType Directory | Out-Null
        foreach ($file in (Get-ChildItem -LiteralPath $localOut -File -Recurse)) {
            if ($file.Extension -in '.lic', '.log') { continue }
            $target = Join-Path $destination $file.FullName.Substring($localOut.Length + 1)
            New-Item -Path (Split-Path -Parent $target) -ItemType Directory -Force | Out-Null
            Copy-Item -LiteralPath $file.FullName -Destination $target
        }
        Set-Content -LiteralPath (Join-Path $destination 'copy_complete.txt') -Value 'Complete'
        Write-Output "Completed $name"
    } finally {
        Remove-Item -LiteralPath $resolvedScratch -Recurse -Force
    }
}
