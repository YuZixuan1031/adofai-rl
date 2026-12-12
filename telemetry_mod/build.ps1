param([string]$Game = $env:ADOFAI_GAME)
$ErrorActionPreference = 'Stop'
if (-not $Game) {
    $Game = Join-Path ${env:ProgramFiles(x86)} 'Steam\steamapps\common\A Dance of Fire and Ice'
}
if (-not (Test-Path -LiteralPath $Game -PathType Container)) {
    throw 'Pass the game installation folder with -Game.'
}
$managed = Join-Path $Game 'A Dance of Fire and Ice_Data\Managed'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$references = @('Assembly-CSharp.dll','RDTools.dll','UnityEngine.CoreModule.dll','UnityEngine.dll',
                'UnityModManager\UnityModManager.dll','netstandard.dll') | ForEach-Object {
    "/reference:$(Join-Path $managed $_)"
}
& $compiler /nologo /target:library /optimize+ $references "/out:$PSScriptRoot\AdofaiRLObserver.dll" "$PSScriptRoot\Observer.cs"
if ($LASTEXITCODE -ne 0) { throw 'Observer compilation failed.' }
