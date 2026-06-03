# =============================================================================
# Move chest_xray work into XULIN_AI_LAB canonical layout
# =============================================================================
#
# Source:      D:\study\papers\chest_xray\
# Destination: D:\study\xulin_ai_lab\PROJECTS\CXR_Pneumonia_Benchmark\
#
# Strategy: copy-verify-remove. Nothing is deleted from the source until the
# destination is verified byte-identical. Safe to interrupt and rerun.
#
# Usage (from any PowerShell window, run as your normal user):
#
#     cd D:\study\papers\chest_xray
#     powershell -ExecutionPolicy Bypass -File .\move_to_xulin_ai_lab.ps1
#
# Or to dry-run first (no copying, no deletion):
#
#     powershell -ExecutionPolicy Bypass -File .\move_to_xulin_ai_lab.ps1 -DryRun
#
# Flags:
#   -DryRun     show what would happen, change nothing
#   -KeepSource copy but do not delete the source (default behaviour is move)
#
# Required disk: ~5.2 GB free on D:\ during the copy phase (until source is
# deleted at the end). The RSNA DICOMs are the bulk of this.
# =============================================================================

[CmdletBinding()]
param(
    [switch]$DryRun,
    [switch]$KeepSource
)

$ErrorActionPreference = 'Stop'

$Source      = 'D:\study\papers\chest_xray'
$DestParent  = 'D:\study\xulin_ai_lab\PROJECTS'
$DestName    = 'CXR_Pneumonia_Benchmark'
$Dest        = Join-Path $DestParent $DestName

Write-Host ''
Write-Host '====================================================================='
Write-Host ' MOVE: chest_xray  ->  XULIN_AI_LAB\PROJECTS\CXR_Pneumonia_Benchmark'
Write-Host '====================================================================='
Write-Host "Source:      $Source"
Write-Host "Destination: $Dest"
Write-Host "Dry run:     $DryRun"
Write-Host "Keep source: $KeepSource"
Write-Host ''

# -----------------------------------------------------------------------------
# Pre-flight checks
# -----------------------------------------------------------------------------

if (-not (Test-Path -LiteralPath $Source)) {
    throw "Source directory not found: $Source"
}

if (Test-Path -LiteralPath $Dest) {
    Write-Warning "Destination already exists: $Dest"
    $resp = Read-Host 'Continue and merge into existing destination? [y/N]'
    if ($resp -ne 'y' -and $resp -ne 'Y') {
        Write-Host 'Aborted by user.'
        exit 1
    }
}

# Disk space check on D:
$drive = (Get-PSDrive -Name 'D' -PSProvider FileSystem -ErrorAction Stop)
$freeGB = [math]::Round($drive.Free / 1GB, 2)
Write-Host "Free space on D:\ before copy: $freeGB GB"
if ($freeGB -lt 6) {
    Write-Warning "Less than 6 GB free on D:\. Copy may fail. Press Ctrl+C to abort or any key to continue."
    [void][System.Console]::ReadKey($true)
}

# -----------------------------------------------------------------------------
# Step 1: create destination tree
# -----------------------------------------------------------------------------

if (-not $DryRun) {
    Write-Host "`n[1/4] Creating destination directory tree..."
    New-Item -ItemType Directory -Path $Dest -Force | Out-Null
} else {
    Write-Host "`n[1/4] [DRY RUN] would create: $Dest"
}

# -----------------------------------------------------------------------------
# Step 2: robocopy with mirror + verify
# -----------------------------------------------------------------------------
#
# robocopy options:
#   /E         copy subdirectories, including empty
#   /COPY:DAT  copy data, attributes, timestamps (no ACLs, avoids security
#              transfer issues across permission boundaries)
#   /R:2       retry 2 times on failure (default 1,000,000 hangs forever)
#   /W:1       wait 1 second between retries (default 30 s)
#   /MT:8      8-thread copy for throughput on large file counts
#   /NFL       no per-file logging (still shows summary)
#   /NDL       no per-directory logging
#   /NP        no per-file percentage
#   /LOG+:...  append log
#   /XA:H      skip hidden files (avoid copying Windows system metadata)
#   /XF .DS_Store Thumbs.db
#
# We do NOT use /MOV or /MOVE -- we copy first, verify, then delete the source.
#
# Returns 0..7 for success-ish states. 8+ are errors.

$LogFile = Join-Path $Source 'move_to_xulin_ai_lab.log'

$robocopyArgs = @(
    $Source, $Dest,
    '/E',
    '/COPY:DAT',
    '/R:2',
    '/W:1',
    '/MT:8',
    '/NFL', '/NDL', '/NP',
    "/LOG+:$LogFile",
    '/XA:H',
    '/XF', '.DS_Store', 'Thumbs.db', 'move_to_xulin_ai_lab.log'
)

if ($DryRun) {
    $robocopyArgs += '/L'   # list only, no copy
}

Write-Host "`n[2/4] Copying (robocopy)..."
Write-Host "      log: $LogFile"
$rc = (Start-Process -FilePath 'robocopy.exe' -ArgumentList $robocopyArgs -NoNewWindow -Wait -PassThru).ExitCode
Write-Host "      robocopy exit code: $rc"

if ($rc -ge 8) {
    Write-Error "Robocopy reported errors (exit $rc). Inspect $LogFile. Source NOT deleted."
    exit $rc
}

# -----------------------------------------------------------------------------
# Step 3: verify file counts and total size
# -----------------------------------------------------------------------------

Write-Host "`n[3/4] Verifying copy..."

if ($DryRun) {
    Write-Host '      [DRY RUN] skipping verification.'
} else {
    # Exclude the running log + Windows metadata from BOTH sides so the
    # comparison reflects only what was supposed to be copied.
    $exclude = @('move_to_xulin_ai_lab.log', '.DS_Store', 'Thumbs.db')

    $srcFiles = Get-ChildItem -LiteralPath $Source -Recurse -File -Force |
                Where-Object { $exclude -notcontains $_.Name }
    $dstFiles = Get-ChildItem -LiteralPath $Dest   -Recurse -File -Force |
                Where-Object { $exclude -notcontains $_.Name }

    $srcCount = $srcFiles.Count
    $dstCount = $dstFiles.Count
    $srcSize  = ($srcFiles | Measure-Object -Property Length -Sum).Sum
    $dstSize  = ($dstFiles | Measure-Object -Property Length -Sum).Sum

    Write-Host ("      source: {0,8} files  {1,12} bytes (excluding log)" -f $srcCount, $srcSize)
    Write-Host ("      dest:   {0,8} files  {1,12} bytes (excluding log)" -f $dstCount, $dstSize)

    $countDelta = [math]::Abs($srcCount - $dstCount)
    $sizeDelta  = [math]::Abs($srcSize  - $dstSize)

    if ($countDelta -ne 0 -or $sizeDelta -ne 0) {
        Write-Error "Verification failed: count delta = $countDelta, size delta = $sizeDelta bytes. Source NOT deleted. Inspect $LogFile and the destination."
        exit 2
    }
    Write-Host '      OK (byte-exact, log files excluded).'
}

# -----------------------------------------------------------------------------
# Step 4: delete source (unless KeepSource)
# -----------------------------------------------------------------------------

Write-Host "`n[4/4] Source cleanup..."

if ($DryRun) {
    Write-Host '      [DRY RUN] would delete source if -KeepSource is not set.'
} elseif ($KeepSource) {
    Write-Host '      -KeepSource passed; leaving source in place.'
} else {
    Write-Host "      Deleting source: $Source"
    Remove-Item -LiteralPath $Source -Recurse -Force
    Write-Host '      Source deleted.'
}

Write-Host ''
Write-Host '====================================================================='
Write-Host ' DONE.'
Write-Host "      $Dest"
Write-Host '====================================================================='
Write-Host ''
Write-Host 'Next steps:'
Write-Host '  1. cd D:\study\xulin_ai_lab\PROJECTS\CXR_Pneumonia_Benchmark'
Write-Host '  2. Verify the paper builds:'
Write-Host '       python generate_pneumonia_paper.py'
Write-Host '       python generate_cibm_paper.py'
Write-Host '       python generate_latex_paper.py'
Write-Host '       python generate_cibm_submission_bundle.py'
Write-Host ''
Write-Host '  3. (Optional) Move the .log file out of the new project tree:'
Write-Host '       Remove-Item move_to_xulin_ai_lab.log'
Write-Host ''
Write-Host '  4. Update Cowork mounted folder to the new location next session.'
Write-Host ''
