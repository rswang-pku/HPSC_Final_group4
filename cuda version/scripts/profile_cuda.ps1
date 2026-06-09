$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\laplace_cuda.exe")) {
    powershell -ExecutionPolicy Bypass -File .\build_cuda.ps1
}

New-Item -ItemType Directory -Force -Path results | Out-Null

$baseArgs = "--nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --no-verify"

if (Get-Command nsys.exe -ErrorAction SilentlyContinue) {
    Write-Host "Nsight Systems found. Generating results\nsys_laplace_cuda.*"
    nsys profile --stats=true --force-overwrite=true --output results\nsys_laplace_cuda .\laplace_cuda.exe $baseArgs
} else {
    Write-Host "nsys.exe was not found. Falling back to built-in CUDA event timing."
    .\laplace_cuda.exe $baseArgs | Tee-Object -FilePath results\profile_builtin.txt
}

if (Get-Command ncu.exe -ErrorAction SilentlyContinue) {
    Write-Host "Nsight Compute found. Generating results\ncu_laplace_cuda.*"
    ncu --set speed-of-light --target-processes all --export results\ncu_laplace_cuda --force-overwrite .\laplace_cuda.exe $baseArgs
} else {
    Write-Host "ncu.exe was not found. Kernel-level Nsight Compute metrics were skipped."
}
