param(
    [ValidateSet('Pilot','First','Main','Check')][string]$Stage='Pilot',
    [ValidateSet('trap','pin')][string]$Model='trap',
    [string]$Python='python',
    [string]$Install='C:\Program Files\nextnano\2026_05_19\nextnano++',
    [string]$License=(Join-Path $env:USERPROFILE 'Documents\nextnano\License_nnp.lic'),
    [ValidateRange(1,256)][int]$Threads=3,
    [ValidateRange(1,1024)][int]$HeadroomGiB=16)
$ErrorActionPreference='Stop'
$dest=Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) ('output\'+(Split-Path $PSScriptRoot -Leaf))
$opts=@{Python=$Python;Install=$Install;License=$License;Threads=$Threads;HeadroomGiB=$HeadroomGiB}
$pilot=@('bulk','trap40','trap50')
$fine=@('fineTrap40','fineTrap50')
if ($Model -eq 'pin') { $pilot=@('bulk','mix32','mix50'); $fine=@('full32','full50') }
function Test-Stage1541([string]$Name) {
    & $Python (Join-Path $PSScriptRoot 'evaluate.py') --model $Model --stage $Name
    if ($LASTEXITCODE -ne 0) { throw "STOP at $Name. See gate report in $dest" }
}
function Invoke-Remaining1541([string[]]$Names) {
    foreach ($name in $Names) {
        if (!(Test-Path -LiteralPath (Join-Path $dest $name))) {
            & (Join-Path $PSScriptRoot 'run.ps1') -Cases $name @opts
        }
    }
}
& $Python -c "import numpy as np; print('NumPy',np.__version__); np.trapezoid"
if ($LASTEXITCODE -ne 0) {throw 'Windows Python and NumPy 2.x are required'}
& $Python (Join-Path $PSScriptRoot 'prepare.py')
if ($LASTEXITCODE -ne 0) {throw 'Input check failed'}
if ($Stage -eq 'Pilot') { Invoke-Remaining1541 $pilot }
Test-Stage1541 'pilot'
if ($Stage -eq 'Pilot') { return }
if ($Stage -eq 'Check') {
    if (Test-Path -LiteralPath (Join-Path $dest $fine[0])) { Test-Stage1541 'first' }
    if (Test-Path -LiteralPath (Join-Path $dest $fine[1])) { Test-Stage1541 'final' }
    return
}
Invoke-Remaining1541 @($fine[0])
Test-Stage1541 'first'
if ($Stage -eq 'First') { return }
Invoke-Remaining1541 @($fine[1])
Test-Stage1541 'final'
