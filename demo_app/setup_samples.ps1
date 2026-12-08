$ErrorActionPreference = 'Stop'
$sampleUrl = 'https://github.com/aBaoN9/me-stgcn-ta-fall-detection/releases/download/demo-samples-v1/demo-samples-v1.zip'
$sampleHash = '4A5CF74945646AD800B66B2E10EBB2C8C184FFC53FD027612ED4DF9B40C159F6'
$poseUrl = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task'
$poseHash = '5134A3AAD27A58B93DA0088D431F366DA362B44E3CCFBE3462B3827A839011B1'

function Assert-Hash($Path, $Hash) {
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Hash) {
        throw "SHA-256 mismatch: $Path"
    }
}

$samples = Join-Path $PSScriptRoot 'samples'
$poseDir = Join-Path $PSScriptRoot 'model_release'
$pose = Join-Path $poseDir 'pose_landmarker_full.task'
$zip = [IO.Path]::GetTempFileName()
$tempPose = [IO.Path]::GetTempFileName()
try {
    Write-Host 'Downloading demo samples...'
    Invoke-WebRequest -UseBasicParsing -Uri $sampleUrl -OutFile $zip
    Assert-Hash $zip $sampleHash

    $core = Get-Content -LiteralPath (Join-Path $samples 'catalog.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    $external = Get-Content -LiteralPath (Join-Path $samples 'external_catalog.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    $media = @($core | ForEach-Object { $_.file; $_.poster }) +
        @($external | ForEach-Object { "$($_.id).mp4"; "$($_.id).jpg" })
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        foreach ($name in $media) {
            if ($name -cnotmatch '^[a-z0-9-]+\.(mp4|jpg)$' -or -not $archive.GetEntry($name)) {
                throw "Invalid or missing media entry: $name"
            }
        }
        if (-not (Test-Path -LiteralPath $pose) -or (Get-FileHash -LiteralPath $pose).Hash -ne $poseHash) {
            Write-Host 'Downloading MediaPipe Pose Landmarker Full v1...'
            Invoke-WebRequest -UseBasicParsing -Uri $poseUrl -OutFile $tempPose
            Assert-Hash $tempPose $poseHash
            New-Item -ItemType Directory -Force -Path $poseDir | Out-Null
            Copy-Item -LiteralPath $tempPose -Destination $pose -Force
        }
        foreach ($name in $media) {
            [IO.Compression.ZipFileExtensions]::ExtractToFile(
                $archive.GetEntry($name), (Join-Path $samples $name), $true
            )
        }
    } finally {
        $archive.Dispose()
    }
    Write-Host "Ready: $($media.Count / 2) demo clips and the pose model."
} finally {
    Remove-Item -LiteralPath $zip, $tempPose -ErrorAction SilentlyContinue
}
