# Remote access for Pi NVR when Cloudflare/Tailscale edge ports are blocked.
# Keeps an SSH reverse tunnel open (localhost.run, then Serveo fallback).
# Usage: powershell -ExecutionPolicy Bypass -File .\start_remote_access.ps1
# Also registered as Windows task: PiNVR-RemoteAccess (At logon)

$ErrorActionPreference = "Continue"
$PiHost = "192.168.1.12"
$PiPort = 8080
$UrlFile = Join-Path $PSScriptRoot "remote_url.txt"

Write-Host "Starting remote tunnel to http://${PiHost}:${PiPort} ..."
Write-Host "Leave this window open. Public URL prints below and in remote_url.txt"
Write-Host ""

function Start-Tunnel([string]$Target) {
    Write-Host "$(Get-Date -Format o) connecting via $Target ..."
    if ($Target -eq "localhost.run") {
        ssh -T -o StrictHostKeyChecking=accept-new `
            -o ServerAliveInterval=30 `
            -o ServerAliveCountMax=3 `
            -o ExitOnForwardFailure=yes `
            -R 80:${PiHost}:${PiPort} `
            nokey@localhost.run 2>&1 | ForEach-Object {
                $_
                if ($_ -match 'https://\S+') {
                    $Matches[0] | Set-Content -Path $UrlFile -Encoding ascii
                }
            }
    } else {
        ssh -T -o StrictHostKeyChecking=accept-new `
            -o ServerAliveInterval=30 `
            -o ServerAliveCountMax=3 `
            -o ExitOnForwardFailure=yes `
            -R 80:${PiHost}:${PiPort} `
            serveo.net 2>&1 | ForEach-Object {
                $_
                if ($_ -match 'https://\S+') {
                    $Matches[0] | Set-Content -Path $UrlFile -Encoding ascii
                }
            }
    }
}

$i = 0
while ($true) {
    if (($i % 2) -eq 0) { Start-Tunnel "localhost.run" } else { Start-Tunnel "serveo.net" }
    $i++
    Write-Host "$(Get-Date -Format o) tunnel dropped; reconnecting in 5s..."
    Start-Sleep -Seconds 5
}
