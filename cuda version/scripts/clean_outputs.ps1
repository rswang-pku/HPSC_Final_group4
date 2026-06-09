$ErrorActionPreference = "Stop"

$rootFiles = @(
    "field_test.bin",
    "field_final_1024.bin",
    "field_every250_1024.bin",
    "field_every250_1thread.bin",
    "laplace_cuda.lib",
    "laplace_cuda.exp"
)

foreach ($file in $rootFiles) {
    if (Test-Path -LiteralPath $file) {
        Remove-Item -LiteralPath $file -Force
    }
}

if (Test-Path -LiteralPath "outputs") {
    Get-ChildItem -LiteralPath "outputs" -Filter "*.bin" | Remove-Item -Force
}

if (Test-Path -LiteralPath "docx_render_cuda") {
    $items = Get-ChildItem -LiteralPath "docx_render_cuda" -Force
    if ($items.Count -eq 0) {
        Remove-Item -LiteralPath "docx_render_cuda" -Force
    }
}

Write-Host "Cleaned generated binary outputs and build intermediates."
