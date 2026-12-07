$ErrorActionPreference = "Continue"
$Pi = "192.168.1.12:8080"
$Log = Join-Path $PSScriptRoot "lhr_tunnel.log"
$UrlFile = Join-Path $PSScriptRoot "remote_url.txt"

while ($true) {
    "$(Get-Date -Format o) connecting localhost.run..." | Tee-Object -FilePath $Log -Append
    ssh -T -o StrictHostKeyChecking=accept-new `
        -o ServerAliveInterval=30 `
        -o ServerAliveCountMax=3 `
        -o ExitOnForwardFailure=yes `
        -R "80:$Pi" `
        nokey@localhost.run 2>&1 | ForEach-Object {
            $_ | Tee-Object -FilePath $Log -Append
            if ($_ -match 'https://[a-z0-9-]+\.app\.lhr\.life') {
                $Matches[0] | Set-Content -Path $UrlFile -Encoding ascii
            }
        }
    "$(Get-Date -Format o) dropped; retry in 5s" | Tee-Object -FilePath $Log -Append
    Start-Sleep -Seconds 5
}
