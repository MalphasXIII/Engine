$ErrorActionPreference = 'Stop'
$scriptFile = Join-Path (Split-Path -Parent $PSScriptRoot) 'kroll.ps1'
$shell = (Get-Process -Id $PID).Path
$temp = Join-Path ([IO.Path]::GetTempPath()) ("Kroll [essai] d'été " + [Guid]::NewGuid().ToString('N'))
$code = 0

function Assert-True([bool]$Value, [string]$Message) { if (-not $Value) { throw $Message } }
function Run-Case([string[]]$Arguments, [int]$Expected) {
    $output = & $shell -NoProfile -File $scriptFile @Arguments -Json
    Assert-True ($LASTEXITCODE -eq $Expected) ("Code attendu {0}. Sortie {1}" -f $Expected, ($output -join ' '))
    return ($output -join [Environment]::NewLine) | ConvertFrom-Json
}
try {
    [void][IO.Directory]::CreateDirectory($temp)
    $dest = Join-Path $temp 'destination'
    [void](Run-Case @('-Action', 'introuvable', '-Root', $temp) 2)
    [void](Run-Case @('-Action', 'Install', '-Root', $temp, '-Engine', 'introuvable') 2)
    [void](Run-Case @('-Action', 'Install', '-Root', $temp, '-InstallDir', $dest, '-WhatIf') 0)
    Assert-True (-not (Test-Path -LiteralPath $dest)) 'WhatIf a modifié la destination.'
    [void][IO.Directory]::CreateDirectory((Join-Path $temp 'rust\host'))
    [IO.File]::WriteAllText((Join-Path $temp 'rust\host\Cargo.toml'), 'fixture')
    [void][IO.Directory]::CreateDirectory((Join-Path $temp 'build\nemochonk'))
    [void][IO.Directory]::CreateDirectory((Join-Path $temp 'build\cargo\release'))
    [void][IO.Directory]::CreateDirectory((Join-Path $temp 'config'))
    [IO.File]::WriteAllText((Join-Path $temp 'config\engine.json'), '{}')
    [IO.File]::WriteAllText((Join-Path $temp 'build\nemochonk\eng_nemo.dll'), 'factice')
    foreach ($name in @('kroll-engine.exe','eng-ui.exe','eng-bench.exe','eng-fetch.exe')) {
        [IO.File]::WriteAllText((Join-Path $temp ("build\cargo\release\{0}" -f $name)), 'factice')
    }
    [void](Run-Case @('-Action', 'Install', '-Root', $temp, '-InstallDir', $dest) 0)
    $config = Join-Path $dest 'config\engine.json'
    [IO.File]::WriteAllText($config, 'personnalisée')
    [void](Run-Case @('-Action', 'Install', '-Root', $temp, '-InstallDir', $dest) 0)
    Assert-True ([IO.File]::ReadAllText($config) -eq 'personnalisée') 'La configuration a été remplacée.'
    $changed = Join-Path $dest 'eng-ui.exe'
    $added = Join-Path $dest 'fichier ajouté'
    [IO.File]::WriteAllText($changed, 'modifié')
    [IO.File]::WriteAllText($added, 'ajouté')
    $manifest = Join-Path $dest 'install-manifest.json'
    $original = [IO.File]::ReadAllText($manifest)
    [IO.File]::WriteAllText($manifest, '{"version":1,"files":[{"path":"../eng_core.dll","sha256":"0000000000000000000000000000000000000000000000000000000000000000","size":0}]}')
    [void](Run-Case @('-Action', 'Uninstall', '-Root', $temp, '-InstallDir', $dest) 2)
    Assert-True (Test-Path -LiteralPath (Join-Path $dest 'eng_core.dll')) 'Un manifeste corrompu a engagé la suppression.'
    [IO.File]::WriteAllText($manifest, $original)
    [void](Run-Case @('-Action', 'Uninstall', '-Root', $temp, '-InstallDir', $dest) 0)
    foreach ($path in @($changed, $added, $config)) {
        Assert-True (Test-Path -LiteralPath $path) ("Fichier supprimé : {0}" -f $path)
    }
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dest 'eng_core.dll'))) 'Le binaire intact est encore présent.'
} catch {
    [Console]::Error.WriteLine($_.ToString())
    $code = 1
} finally {
    # This removes only the private temporary fixture created by this test.
    if ([IO.Directory]::Exists($temp)) { [IO.Directory]::Delete($temp, $true) }
}
exit $code
