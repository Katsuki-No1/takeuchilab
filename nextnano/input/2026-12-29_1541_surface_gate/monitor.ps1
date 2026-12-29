# Poll Windows counters without WMI overhead. All byte counts are raw bytes.
if (-not ('WinRam1541' -as [type])) {
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class WinRam1541 {
    [StructLayout(LayoutKind.Sequential)]
    public struct Perf {
        public uint cb;
        public UIntPtr CommitTotal, CommitLimit, CommitPeak, PhysicalTotal, PhysicalAvailable;
        public UIntPtr SystemCache, KernelTotal, KernelPaged, KernelNonpaged, PageSize;
        public uint HandleCount, ProcessCount, ThreadCount;
    }
    [DllImport("psapi.dll", SetLastError = true)]
    public static extern bool GetPerformanceInfo(out Perf p, int size);
    public static long[] Read() {
        Perf p;
        if (!GetPerformanceInfo(out p, Marshal.SizeOf(typeof(Perf)))) throw new Exception("memory counters unavailable");
        long unit = (long)p.PageSize.ToUInt64();
        return new long[] {(long)p.PhysicalAvailable.ToUInt64()*unit,
          ((long)p.CommitLimit.ToUInt64()-(long)p.CommitTotal.ToUInt64())*unit,
          (long)p.PhysicalTotal.ToUInt64()*unit, (long)p.CommitLimit.ToUInt64()*unit};
    }
}
'@
}
function Watch-Solver1541 {
    param($Process, $File, $Clock)
    $criticalSince = $null
    $nextReport = 0
    $reason = ''
    if (!$Process.HasExited) {
        try { $Process.PriorityClass = 'BelowNormal' } catch { Write-Warning 'Priority unchanged' }
    }
    $writer = [IO.StreamWriter]::new($File, $false)
    $writer.AutoFlush = $true
    $writer.WriteLine('elapsed_ms,ws_bytes,peak_ws_bytes,private_bytes,available_bytes,commit_left_bytes,physical_total_bytes,commit_limit_bytes,cpu_ms')
    try {
        while (!$Process.HasExited) {
            $ram = [WinRam1541]::Read()
            $Process.Refresh()
            if ($Process.HasExited) { break }
            $ms = $Clock.ElapsedMilliseconds
            $writer.WriteLine((@($ms,$Process.WorkingSet64,$Process.PeakWorkingSet64,$Process.PrivateMemorySize64,$ram[0],$ram[1],$ram[2],$ram[3],[long]$Process.TotalProcessorTime.TotalMilliseconds) -join ','))
            if ($ms -ge $nextReport) {
                Write-Host ("{0:n0}s  working {1:n0} MiB  peak {2:n0} MiB  available {3:n0} MiB  commit left {4:n0} MiB" -f ($ms/1000),($Process.WorkingSet64/1MB),($Process.PeakWorkingSet64/1MB),($ram[0]/1MB),($ram[1]/1MB))
                $nextReport = $ms + 60000
            }
            if ($ram[0] -lt 350MB) {
                if ($null -eq $criticalSince) { $criticalSince = $ms }
                if ($ms - $criticalSince -ge 12000) { $reason = 'RAM below 350 MiB for 12 s' }
            } else { $criticalSince = $null }
            if ($ram[1] -lt 1536MB) { $reason = 'commit headroom below 1536 MiB' }
            if ($reason) {
                Write-Warning $reason
                $reason | Set-Content -LiteralPath ($File + '.stop.txt')
                if (!$Process.HasExited) { $Process.Kill() }
                break
            }
            [void]$Process.WaitForExit(2000)
        }
    } finally {
        $writer.Dispose()
        if (!$Process.HasExited -and !$Process.WaitForExit(1500)) { $Process.Kill() }
        $Process.WaitForExit()
    }
}
