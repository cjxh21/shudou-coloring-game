# Only this Windows user can decrypt this DPAPI-protected value.
$ErrorActionPreference = 'Stop'
$folder = Join-Path $env:LOCALAPPDATA 'minigame-ios'
$path = Join-Path $folder 'vibetoken.dpapi'
$value = Read-Host 'VibeToken API key' -AsSecureString
try {
    if ($value.Length -lt 16) { throw 'Invalid key length.' }
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    ConvertFrom-SecureString -SecureString $value | Set-Content -LiteralPath $path -Encoding ascii
    Write-Output 'VibeToken key saved for the current Windows user (DPAPI).'
} finally {
    $value.Dispose()
}
