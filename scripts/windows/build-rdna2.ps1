#Requires -Version 5.1
<#
.SYNOPSIS
Build PolyStrata-RDNA2's strata-poly.exe on Windows with ROCm (TheRock) + MSVC + Ninja.

.DESCRIPTION
Configures engine/ with the hip-compile preset and builds the strata-poly target.
Defaults to gfx1031 (RX 6750 GRE / RX 6700 XT family) and can be overridden with
-Architecture, e.g. gfx1030, gfx1032, or "gfx1100;gfx1201".

KVMem core source is optional at compile time; pass -KvmemSourceDir <kvmem repo>\kvmem
to enable it (the production KVMem worker expects it).

.EXAMPLE
.\build-rdna2.ps1 -RocmPath G:\rocm -KvmemSourceDir G:\kvmem\kvmem

.EXAMPLE
.\build-rdna2.ps1 -Architecture gfx1100 -Clean
#>
[CmdletBinding()]
param(
    [string]$Architecture = 'gfx1031',
    [string]$RocmPath = $env:HIP_PATH,
    [string]$MsvcRoot = '',
    [string]$WindowsSdkRoot = 'C:\Program Files (x86)\Windows Kits\10',
    [string]$WindowsSdkVersion = '',
    [string]$KvmemSourceDir = $env:STRATA_KVMEM_SOURCE_DIR,
    [string]$BuildDir = '',
    [int]$Jobs = 6,
    [string]$Cmake = '',
    [string]$Ninja = '',
    [switch]$Clean,
    [switch]$NoReconfigure,
    [switch]$ConfigureOnly
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$EngineDir = Join-Path $RepoRoot 'engine'

function Resolve-Msvc([string]$Path) {
    if ($Path) {
        if (-not (Test-Path -LiteralPath $Path)) { throw "MSVC path not found: $Path" }
        $p = (Resolve-Path -LiteralPath $Path).Path
        if (Test-Path (Join-Path $p 'VC\Tools\MSVC')) { $p = Join-Path $p 'VC\Tools\MSVC' }
        if (Test-Path (Join-Path $p 'include\vcruntime.h')) { return $p }
        $ver = Get-ChildItem -LiteralPath $p -Directory -ErrorAction SilentlyContinue |
            Where-Object { Test-Path (Join-Path $_.FullName 'include\vcruntime.h') } |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($ver) { return $ver.FullName }
        throw "MSVC toolset not found under: $Path"
    }
    $candidates = @()
    if ($env:VCToolsInstallDir) { $candidates += $env:VCToolsInstallDir }
    $candidates += 'C:\BuildTools2022\VC\Tools\MSVC'
    foreach ($pattern in @(
            'C:\Program Files\Microsoft Visual Studio\2022\*\VC\Tools\MSVC',
            'C:\Program Files (x86)\Microsoft Visual Studio\2022\*\VC\Tools\MSVC',
            'C:\Program Files\Microsoft Visual Studio\2019\*\VC\Tools\MSVC',
            'C:\Program Files (x86)\Microsoft Visual Studio\2019\*\VC\Tools\MSVC')) {
        $candidates += Get-ChildItem $pattern -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            try { return Resolve-Msvc $c } catch { }
        }
    }
    throw 'MSVC toolset not found. Install Visual Studio Build Tools 2022 (C++ workload) or pass -MsvcRoot.'
}

function Resolve-Tool([string]$Given, [string]$Name, [string[]]$Fallbacks) {
    if ($Given) {
        if (Test-Path -LiteralPath $Given) { return (Resolve-Path -LiteralPath $Given).Path }
        $cmd = Get-Command $Given -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        throw "$Name not found: $Given"
    }
    foreach ($f in $Fallbacks) {
        if ($f -and (Test-Path -LiteralPath $f)) { return (Resolve-Path -LiteralPath $f).Path }
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "$Name not found. Install it or pass -$Name <path>."
}

if (-not $RocmPath) { throw 'ROCm/TheRock path not set. Pass -RocmPath <dir> (or set HIP_PATH).' }
if (-not (Test-Path -LiteralPath $RocmPath)) { throw "ROCm path not found: $RocmPath" }
$RocmPath = (Resolve-Path -LiteralPath $RocmPath).Path
$ClangXX = Join-Path $RocmPath 'lib\llvm\bin\clang++.exe'
$Clang = Join-Path $RocmPath 'lib\llvm\bin\clang.exe'
if (-not (Test-Path -LiteralPath $ClangXX) -or -not (Test-Path -LiteralPath $Clang)) {
    throw "clang/clang++ not found under $RocmPath\lib\llvm\bin"
}

$Msvc = Resolve-Msvc $MsvcRoot
if (-not (Test-Path -LiteralPath $WindowsSdkRoot)) { throw "Windows SDK not found: $WindowsSdkRoot" }
$WindowsSdkRoot = (Resolve-Path -LiteralPath $WindowsSdkRoot).Path
if (-not $WindowsSdkVersion) {
    $sdk = Get-ChildItem (Join-Path $WindowsSdkRoot 'Include') -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName 'um\windows.h') } |
        Sort-Object Name -Descending | Select-Object -First 1
    if (-not $sdk) { throw "No Windows SDK headers found under $WindowsSdkRoot\Include" }
    $WindowsSdkVersion = $sdk.Name
}
if (-not (Test-Path (Join-Path $WindowsSdkRoot "Include\$WindowsSdkVersion\um\windows.h"))) {
    throw "Windows SDK $WindowsSdkVersion not found under $WindowsSdkRoot"
}

$CmakeExe = Resolve-Tool $Cmake 'cmake' @()
$NinjaExe = Resolve-Tool $Ninja 'ninja' @()
$cmakeDir = Split-Path -Parent $CmakeExe
$ninjaDir = Split-Path -Parent $NinjaExe

if (-not $BuildDir) { $BuildDir = Join-Path $EngineDir 'build\hip-compile' }
if ($Clean -and (Test-Path -LiteralPath $BuildDir)) {
    Write-Host "Cleaning $BuildDir"
    Remove-Item -LiteralPath $BuildDir -Recurse -Force
}

$env:HIP_PATH = $RocmPath
$env:HIP_PLATFORM = 'amd'
$env:INCLUDE = "$Msvc\include;$WindowsSdkRoot\Include\$WindowsSdkVersion\ucrt;$WindowsSdkRoot\Include\$WindowsSdkVersion\um;$WindowsSdkRoot\Include\$WindowsSdkVersion\shared"
$env:LIB = "$Msvc\lib\x64;$WindowsSdkRoot\Lib\$WindowsSdkVersion\ucrt\x64;$WindowsSdkRoot\Lib\$WindowsSdkVersion\um\x64"
$env:Path = "$WindowsSdkRoot\bin\$WindowsSdkVersion\x64;$RocmPath\bin;$RocmPath\lib\llvm\bin;$cmakeDir;$ninjaDir;$Msvc\bin\Hostx64\x64;$env:Path"

if ($KvmemSourceDir) {
    if (-not (Test-Path -LiteralPath $KvmemSourceDir)) { throw "KVMem source dir not found: $KvmemSourceDir" }
    $KvmemSourceDir = (Resolve-Path -LiteralPath $KvmemSourceDir).Path
    if (-not (Test-Path (Join-Path $KvmemSourceDir 'include\kvmem\memory_contract.hpp'))) {
        throw "STRATA_KVMEM_SOURCE_DIR must point to the kvmem/ directory (found no include/kvmem/memory_contract.hpp): $KvmemSourceDir"
    }
} else {
    Write-Warning 'KvmemSourceDir not set: building without the KVMem core adapter (production KVMem worker needs it). Pass -KvmemSourceDir <kvmem repo>\kvmem.'
}

$defaultBuildDir = Join-Path $EngineDir 'build\hip-compile'
$cache = Join-Path $BuildDir 'CMakeCache.txt'
$needConfigure = -not $NoReconfigure -or -not (Test-Path -LiteralPath $cache)
if ($needConfigure) {
    $defs = @(
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_HIP_ARCHITECTURES=$Architecture",
        "-DCMAKE_HIP_PLATFORM=amd",
        "-DCMAKE_HIP_COMPILER=$ClangXX",
        "-DCMAKE_C_COMPILER=$Clang",
        "-DCMAKE_CXX_COMPILER=$ClangXX",
        "-DCMAKE_MAKE_PROGRAM=$NinjaExe"
    )
    if ($KvmemSourceDir) { $defs += "-DSTRATA_KVMEM_SOURCE_DIR=$KvmemSourceDir" }
    Push-Location $EngineDir
    try {
        if ($BuildDir -ieq $defaultBuildDir) {
            Write-Host "Configuring with preset hip-compile (architecture: $Architecture)"
            & $CmakeExe --preset hip-compile @defs
        } else {
            Write-Host "Configuring into $BuildDir (architecture: $Architecture)"
            & $CmakeExe -S $EngineDir -B $BuildDir -G Ninja `
                -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_PORTABLE=ON -DSTRATA_BUILD_TESTS=OFF @defs
        }
        if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

if ($ConfigureOnly) {
    Write-Host "Configure OK: $BuildDir"
    exit 0
}

Write-Host "Building strata-poly (jobs: $Jobs)"
& $CmakeExe --build $BuildDir --target strata-poly -- -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "cmake build failed with exit code $LASTEXITCODE" }

$exe = Join-Path $BuildDir 'strata-poly.exe'
if (Test-Path -LiteralPath $exe) {
    $item = Get-Item -LiteralPath $exe
    $hash = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
    Write-Host ("Build OK: {0} ({1:N1} MB, SHA256 {2})" -f $item.FullName, ($item.Length / 1MB), $hash)
}
