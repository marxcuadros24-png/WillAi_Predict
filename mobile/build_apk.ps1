param(
    [string]$Variant = "Release"
)

$ErrorActionPreference = "Stop"

# 1. Configurar JAVA_HOME y ANDROID_HOME
$jdkPath = "C:\Program Files\Android\openjdk\jdk-21.0.8"
if (-not (Test-Path $jdkPath)) {
    $jdkPath = "C:\Program Files\Android\Android Studio\jbr"
}
$env:JAVA_HOME = $jdkPath
$env:PATH = "$jdkPath\bin;" + $env:PATH
$env:ANDROID_HOME = "C:\Users\MARX\AppData\Local\Android\Sdk"

Write-Host "=== WillAI Mobile APK Local Builder ===" -ForegroundColor Cyan
Write-Host "Java Home:    $env:JAVA_HOME"
Write-Host "Android Home: $env:ANDROID_HOME"
Write-Host "Build Variant: $Variant"

# 2. Asegurar local.properties
$androidDir = Join-Path $PSScriptRoot "android"
$localProps = Join-Path $androidDir "local.properties"
$sdkLine = "sdk.dir=C\:\\Users\\MARX\\AppData\\Local\\Android\\Sdk"
Set-Content -Path $localProps -Value $sdkLine -Encoding ASCII

# 3. Ir a la carpeta android y compilar
Set-Location $androidDir
$taskName = if ($Variant -eq "Debug") { "assembleDebug" } else { "assembleRelease" }

Write-Host "Ejecutando .\gradlew.bat $taskName ..." -ForegroundColor Yellow
$startTime = Get-Date

& .\gradlew.bat $taskName --no-daemon

if ($LASTEXITCODE -ne 0) {
    Write-Host "Error durante la compilación de Gradle." -ForegroundColor Red
    exit $LASTEXITCODE
}

# 4. Localizar el APK generado
$outDir = Join-Path $PSScriptRoot "build"
if (-not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Path $outDir | Out-Null
}

$apkSource = if ($Variant -eq "Debug") {
    Join-Path $androidDir "app\build\outputs\apk\debug\app-debug.apk"
} else {
    Join-Path $androidDir "app\build\outputs\apk\release\app-release.apk"
}

if (Test-Path $apkSource) {
    $destApk = Join-Path $outDir "WillAi-v1.1.0-$Variant.apk"
    Copy-Item -Path $apkSource -Destination $destApk -Force
    $sizeMb = [Math]::Round((Get-Item $destApk).Length / 1MB, 2)
    $duration = [Math]::Round(((Get-Date) - $startTime).TotalSeconds, 1)

    Write-Host "========================================" -ForegroundColor Green
    Write-Host "¡APK COMPILADO CON ÉXITO!" -ForegroundColor Green
    Write-Host "Archivo: $destApk" -ForegroundColor Green
    Write-Host "Tamaño:  $sizeMb MB" -ForegroundColor Green
    Write-Host "Tiempo:  $duration segundos" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
} else {
    Write-Host "No se encontró el APK en $apkSource" -ForegroundColor Red
    exit 1
}

