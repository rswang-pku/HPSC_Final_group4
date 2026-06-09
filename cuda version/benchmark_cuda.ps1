$ErrorActionPreference = "Stop"

$runner = ".\laplace_cuda.exe"
$useNative = Test-Path $runner

if (-not $useNative) {
    $python = "python"
    $bundled = "C:\Users\71747\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    if (Test-Path $bundled) {
        $python = $bundled
    }
    $runner = "$python .\laplace_cuda_nvrtc.py"
}

function Invoke-Laplace {
    param([string]$ArgsLine)
    if ($useNative) {
        Invoke-Expression ".\laplace_cuda.exe $ArgsLine"
    } else {
        Invoke-Expression "$runner $ArgsLine"
    }
}

Write-Host "Correctness and convergence on 128 x 128"
Invoke-Laplace "--nx 128 --ny 128 --method jacobi --max-iters 40000 --tol 1e-8 --check-every 200"
Invoke-Laplace "--nx 128 --ny 128 --method rbgs --max-iters 40000 --tol 1e-8 --check-every 200"
Invoke-Laplace "--nx 128 --ny 128 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200"

Write-Host ""
Write-Host "Fixed-iteration performance on 1024 x 1024"
Invoke-Laplace "--nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --no-verify"
Invoke-Laplace "--nx 1024 --ny 1024 --method jacobi-shared --max-iters 1000 --tol 0 --check-every 1000 --no-verify"
Invoke-Laplace "--nx 1024 --ny 1024 --method jacobi --block-x 32 --block-y 8 --max-iters 1000 --tol 0 --check-every 1000 --no-verify"
Invoke-Laplace "--nx 1024 --ny 1024 --method rbgs --max-iters 1000 --tol 0 --check-every 1000 --no-verify"
Invoke-Laplace "--nx 1024 --ny 1024 --method sor --omega 1.85 --max-iters 1000 --tol 0 --check-every 1000 --no-verify"

Write-Host ""
Write-Host "Asynchronous field output on 1024 x 1024"
Invoke-Laplace "--nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_final_1024.bin --io-threads 4 --no-verify"
Invoke-Laplace "--nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_every250_1024.bin --output-every 250 --io-threads 4 --no-verify"
Invoke-Laplace "--nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_every250_1thread.bin --output-every 250 --io-threads 1 --no-verify"
