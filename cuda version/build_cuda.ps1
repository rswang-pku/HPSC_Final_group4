param(
    [string]$Arch = "sm_86"
)

$ErrorActionPreference = "Stop"

function Find-VcVars64 {
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($installPath) {
            $candidate = Join-Path $installPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $candidate) {
                return $candidate
            }
        }
    }

    $commonRoots = @(
        "C:\Program Files\Microsoft Visual Studio\2022",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019"
    )
    foreach ($root in $commonRoots) {
        if (Test-Path $root) {
            $candidate = Get-ChildItem -Path $root -Recurse -Filter vcvars64.bat -ErrorAction SilentlyContinue |
                Select-Object -First 1 -ExpandProperty FullName
            if ($candidate) {
                return $candidate
            }
        }
    }
    return $null
}

$nvccArgs = "-O3 -std=c++17 -arch=$Arch -o laplace_cuda.exe laplace_cuda.cu"
if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
    Invoke-Expression "nvcc $nvccArgs"
    exit $LASTEXITCODE
}

$vcvars = Find-VcVars64
if ($vcvars) {
    & cmd.exe /d /s /c "`"$vcvars`" >nul && nvcc $nvccArgs"
    exit $LASTEXITCODE
}

throw "nvcc was found, but MSVC cl.exe was not found. Install Visual Studio Build Tools with the C++ workload, or run this script from an x64 Native Tools Command Prompt."
