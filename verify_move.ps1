# =============================================================================
# Diagnose a failed move_to_xulin_ai_lab.ps1 verification, then finish the move
# safely if the only differences are expected (log file, hidden files, etc.).
# =============================================================================
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\verify_move.ps1
#
# The script:
#   1. Lists exactly which files exist in source but not in destination.
#   2. Lists exactly which files differ in size.
#   3. If the only mismatches are the script's log file and/or hidden files,
#      offers to delete the source.
#   4. Otherwise refuses to delete and prints what to investigate.
# =============================================================================

[CmdletBinding()]
param(
    [switch]$ForceDelete   # bypass the "expected mismatches only" check
)

$ErrorActionPreference = 'Stop'

$Source = 'D:\study\papers\chest_xray'
$Dest   = 'D:\study\xulin_ai_lab\PROJECTS\CXR_Pneumonia_Benchmark'

if (-not (Test-Path -LiteralPath $Source)) { throw "Source not found: $Source" }
if (-not (Test-Path -LiteralPath $Dest))   { throw "Destination not found: $Dest" }

Write-Host ''
Write-Host '====================================================================='
Write-Host ' Diagnosing move source vs destination'
Write-Host '====================================================================='
Write-Host "Source: $Source"
Write-Host "Dest:   $Dest"
Write-Host ''

Write-Host '[1/3] Indexing files...'
$srcFiles = Get-ChildItem -LiteralPath $Source -Recurse -File -Force
$dstFiles = Get-ChildItem -LiteralPath $Dest   -Recurse -File -Force

$srcRel = @{}
foreach ($f in $srcFiles) {
    $rel = $f.FullName.Substring($Source.Length).TrimStart('\','/')
    $srcRel[$rel] = $f
}
$dstRel = @{}
foreach ($f in $dstFiles) {
    $rel = $f.FullName.Substring($Dest.Length).TrimStart('\','/')
    $dstRel[$rel] = $f
}

Write-Host ("      source: {0,8} files, {1,14:N0} bytes" -f $srcFiles.Count, ($srcFiles | Measure-Object Length -Sum).Sum)
Write-Host ("      dest:   {0,8} files, {1,14:N0} bytes" -f $dstFiles.Count, ($dstFiles | Measure-Object Length -Sum).Sum)
Write-Host ''

Write-Host '[2/3] Finding differences...'

$missingInDest = @()
$sizeMismatch  = @()
foreach ($rel in $srcRel.Keys) {
    if (-not $dstRel.ContainsKey($rel)) {
        $missingInDest += $rel
    } elseif ($dstRel[$rel].Length -ne $srcRel[$rel].Length) {
        $sizeMismatch += [pscustomobject]@{
            Path    = $rel
            SrcSize = $srcRel[$rel].Length
            DstSize = $dstRel[$rel].Length
        }
    }
}

$extraInDest = @()
foreach ($rel in $dstRel.Keys) {
    if (-not $srcRel.ContainsKey($rel)) {
        $extraInDest += $rel
    }
}

# Categorise the missing-in-dest files
$expectedSkipPatterns = @(
    '^move_to_xulin_ai_lab\.log$',  # the script's own growing log
    '^verify_move\.ps1$',           # this script
    '\.DS_Store$',
    'Thumbs\.db$'
)
$isHidden = {
    param($f)
    ($f.Attributes -band [System.IO.FileAttributes]::Hidden) -ne 0
}

$expectedMissing = @()
$unexpectedMissing = @()
foreach ($rel in $missingInDest) {
    $file = $srcRel[$rel]
    $expected = $false
    foreach ($pat in $expectedSkipPatterns) {
        if ($rel -match $pat) { $expected = $true; break }
    }
    if (-not $expected -and (& $isHidden $file)) { $expected = $true }
    if ($expected) { $expectedMissing += $rel }
    else           { $unexpectedMissing += $rel }
}

Write-Host ''
Write-Host '--- missing in destination (expected to be skipped) ---'
if ($expectedMissing.Count -eq 0) {
    Write-Host '  (none)'
} else {
    $expectedMissing | ForEach-Object { Write-Host "  $_" }
}

Write-Host ''
Write-Host '--- missing in destination (UNEXPECTED) ---'
if ($unexpectedMissing.Count -eq 0) {
    Write-Host '  (none)'
} else {
    $unexpectedMissing | Select-Object -First 50 | ForEach-Object { Write-Host "  $_" }
    if ($unexpectedMissing.Count -gt 50) {
        Write-Host "  ... and $($unexpectedMissing.Count - 50) more"
    }
}

Write-Host ''
Write-Host '--- size mismatches ---'
if ($sizeMismatch.Count -eq 0) {
    Write-Host '  (none)'
} else {
    $sizeMismatch | Select-Object -First 20 | Format-Table -AutoSize | Out-String | Write-Host
    if ($sizeMismatch.Count -gt 20) {
        Write-Host "  ... and $($sizeMismatch.Count - 20) more"
    }
}

Write-Host ''
Write-Host '--- extra files in destination (not in source) ---'
if ($extraInDest.Count -eq 0) {
    Write-Host '  (none)'
} else {
    $extraInDest | Select-Object -First 20 | ForEach-Object { Write-Host "  $_" }
}

# -----------------------------------------------------------------------------

Write-Host ''
Write-Host '[3/3] Decision'
Write-Host ''

$safeToDelete = ($unexpectedMissing.Count -eq 0) -and ($sizeMismatch.Count -eq 0)

if ($safeToDelete) {
    Write-Host 'All mismatches are expected (script log, hidden files, this script).' -ForegroundColor Green
    Write-Host 'It is safe to delete the source.'
    Write-Host ''
    $resp = Read-Host 'Delete D:\study\papers\chest_xray now? [y/N]'
    if ($resp -eq 'y' -or $resp -eq 'Y') {
        Write-Host "Deleting $Source ..."
        Remove-Item -LiteralPath $Source -Recurse -Force
        Write-Host 'Source deleted.' -ForegroundColor Green
        Write-Host ''
        Write-Host "Next: cd $Dest"
    } else {
        Write-Host 'Source NOT deleted. You can rerun this script later or use -ForceDelete.'
    }
} else {
    Write-Host 'Unexpected mismatches detected. Source NOT deleted.' -ForegroundColor Yellow
    Write-Host ''
    Write-Host 'Options:'
    Write-Host "  1. Re-run robocopy to fix any missing files:"
    Write-Host "       robocopy `"$Source`" `"$Dest`" /E /COPY:DAT /R:2 /W:1 /MT:8 /XF move_to_xulin_ai_lab.log verify_move.ps1"
    Write-Host "  2. Then re-run this script."
    Write-Host "  3. To override and delete anyway: powershell -File .\verify_move.ps1 -ForceDelete"
    Write-Host ''
    if ($ForceDelete) {
        Write-Host '-ForceDelete was passed. Deleting source despite mismatches.' -ForegroundColor Red
        $resp = Read-Host 'ARE YOU SURE? [y/N]'
        if ($resp -eq 'y' -or $resp -eq 'Y') {
            Remove-Item -LiteralPath $Source -Recurse -Force
            Write-Host 'Source deleted.'
        }
    }
}

Write-Host ''
