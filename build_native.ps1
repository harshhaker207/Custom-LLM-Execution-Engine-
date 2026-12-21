$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Find-VcVars64 {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($installPath) {
            $candidate = Join-Path $installPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $candidate) { return $candidate }
        }
    }

    $roots = @(
        "${env:ProgramFiles}\Microsoft Visual Studio",
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio"
    )
    $versions = @("2022", "2019", "2017")
    $editions = @("BuildTools", "Community", "Professional", "Enterprise")
    foreach ($root in $roots) {
        foreach ($ver in $versions) {
            foreach ($ed in $editions) {
                $candidate = Join-Path $root "$ver\$ed\VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $candidate) { return $candidate }
            }
        }
    }
    return $null
}

function Find-Nvcc {
    $cmd = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    if ($env:CUDA_PATH) {
        $candidate = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
        if (Test-Path $candidate) { return $candidate }
    }

    $cudaRoot = "${env:ProgramFiles}\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $dirs = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending
        foreach ($d in $dirs) {
            $candidate = Join-Path $d.FullName "bin\nvcc.exe"
            if (Test-Path $candidate) { return $candidate }
        }
    }
    return $null
}

function Get-CudaArch {
    $fallback = "sm_89"
    try {
        $raw = & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $raw) {
            $first = ($raw -split "`r?`n" | Where-Object { $_.Trim() -ne "" } | Select-Object -First 1).Trim()
            if ($first -match "^(\d+)\.(\d+)$") {
                return "sm_$($Matches[1])$($Matches[2])"
            }
        }
    } catch {
        # Fallback below
    }
    return $fallback
}

$vcvars = Find-VcVars64
if (-not $vcvars) {
    Write-Error "Could not locate vcvars64.bat. Install Visual Studio C++ Build Tools."
    exit 1
}

$nvcc = Find-Nvcc
if (-not $nvcc) {
    Write-Error "Could not locate nvcc.exe. Install NVIDIA CUDA Toolkit."
    exit 1
}

$arch = Get-CudaArch
Write-Host "[build_native] Using vcvars64: $vcvars"
Write-Host "[build_native] Using nvcc:     $nvcc"
Write-Host "[build_native] Target arch:    $arch"

$cudaSrc = "engine\cuda\quant_kernels.cu"
$cudaOut = "engine\cuda\quant_kernels_v5.dll"
$cpuSrc = "engine\cpu\cpu_quant_avx2.cpp"
$cpuOut = "engine\cpu\cpu_quant_avx2.dll"

if (-not (Test-Path $cudaSrc)) {
    Write-Error "Missing CUDA source: $cudaSrc"
    exit 1
}
if (-not (Test-Path $cpuSrc)) {
    Write-Error "Missing CPU source: $cpuSrc"
    exit 1
}

Write-Host "[build_native] Compiling $cudaSrc -> $cudaOut ..."
$cudaCmd = "`"$vcvars`" > nul && `"$nvcc`" -O3 -arch=$arch --shared -Xcompiler `"/LD /O2`" `"$cudaSrc`" -o `"$cudaOut`""
cmd.exe /c $cudaCmd
if ($LASTEXITCODE -ne 0) {
    Write-Error "CUDA compilation failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host "[build_native] Compiling $cpuSrc -> $cpuOut ..."
$cpuCmd = "`"$vcvars`" > nul && cl /O2 /LD /openmp /arch:AVX2 `"$cpuSrc`" /Fe:`"$cpuOut`""
cmd.exe /c $cpuCmd
if ($LASTEXITCODE -ne 0) {
    Write-Error "CPU AVX2 compilation failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host "[build_native] Build succeeded: $cudaOut, $cpuOut"
exit 0
