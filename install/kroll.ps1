[CmdletBinding()]
param(
    [string]$Action,
    [string]$Root,
    [string]$InstallDir,
    [string]$VulkanSdk = $env:VULKAN_SDK,
    [string]$RustHome,
    [string]$ModelManifest,
    [string]$Engine = 'nemochonk',
    [int]$Jobs = 0,
    [switch]$NoUi,
    [switch]$Json,
    [switch]$WhatIf
)

$ErrorActionPreference = 'Stop'
$script:Records = [System.Collections.Generic.List[object]]::new()
$script:ExitCode = 0
$script:StartedServer = $null
$script:Packages = @('server', 'host', 'ui', 'bench', 'fetch')
# Each engine has its own sources and its own DLL. The one installed is always named eng_core.dll.
$script:Cores = @{ nemochonk = 'eng_nemo.dll'; deepseek = 'eng_core.dll' }
$script:Binaries = @('kroll-engine.exe', 'eng_core.dll', 'eng-ui.exe', 'eng-bench.exe', 'eng-fetch.exe')

function Add-Record([string]$Name, [string]$State, [string]$Detail, [string]$HelpUrl = '') {
    $script:Records.Add([ordered]@{ nom = $Name; etat = $State; detail = $Detail; url = $HelpUrl })
    if (-not $Json) {
        Write-Host ('{0}  {1}  {2}' -f $State, $Name, $Detail)
        if ($HelpUrl) { Write-Host $HelpUrl }
    }
}

function Fail([int]$Code, [string]$Text) {
    $script:ExitCode = $Code
    throw [System.InvalidOperationException]::new($Text)
}

function Full-Path([string]$Value, [string]$Base) {
    if (-not [IO.Path]::IsPathRooted($Value)) { $Value = [IO.Path]::Combine($Base, $Value) }
    return [IO.Path]::GetFullPath($Value)
}

function Find-Application([string]$Name) {
    $result = Get-Command -Name $Name -CommandType Application -ErrorAction SilentlyContinue
    if ($result) { return @($result)[0].Source }
    return $null
}

function Find-VisualStudio {
    $here = ${env:ProgramFiles(x86)}
    $vswhere = if ($here) { Join-Path $here 'Microsoft Visual Studio\Installer\vswhere.exe' } else { $null }
    if (-not $vswhere -or -not (Test-Path -LiteralPath $vswhere -PathType Leaf)) { $vswhere = Find-Application 'vswhere.exe' }
    if ($vswhere) {
        $path = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($LASTEXITCODE -eq 0 -and $path) { return [string]@($path)[0] }
    }
    return $null
}

function Get-Tools {
    $vs = Find-VisualStudio
    $cargo = $null
    if ($RustHome) {
        foreach ($candidate in @((Join-Path $RustHome 'bin\cargo.exe'), (Join-Path $RustHome 'cargo.exe'), (Join-Path $RustHome 'cargo\bin\cargo.exe'))) {
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $cargo = $candidate; break }
        }
    }
    if (-not $cargo) { $cargo = Find-Application 'cargo.exe' }
    $cmake = Find-Application 'cmake.exe'
    $ninja = Find-Application 'ninja.exe'
    $ctest = Find-Application 'ctest.exe'
    if ($vs) {
        if (-not $cmake) {
            $candidate = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $cmake = $candidate }
        }
        if (-not $ninja) {
            $candidate = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $ninja = $candidate }
        }
    }
    if (-not $ctest -and $cmake) {
        $candidate = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $ctest = $candidate }
    }
    $shader = if ($VulkanSdk) { Join-Path $VulkanSdk 'Bin\glslc.exe' } else { $null }
    if (-not $shader -or -not (Test-Path -LiteralPath $shader -PathType Leaf)) { $shader = Find-Application 'glslc.exe' }
    return @{ vs = $vs; cargo = $cargo; cmake = $cmake; ninja = $ninja; ctest = $ctest; glslc = $shader }
}

function Get-ModelRows {
    if (-not $ModelManifest) { return }
    if (-not (Test-Path -LiteralPath $ModelManifest -PathType Leaf)) { Fail 3 'Manifeste du modèle introuvable.' }
    $manifest = Get-Content -LiteralPath $ModelManifest -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($manifest.version -ne 1 -or $null -eq $manifest.files) { Fail 2 'Manifeste du modèle invalide.' }
    $base = Split-Path -Parent $ModelManifest
    foreach ($entry in $manifest.files) {
        $name = [string]$entry.name
        if (-not $name -or $name -match '[\\/:*?"<>|\x00-\x1f]' -or $name -match '\.\.|[ .]$' -or
            $name -match '^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9¹²³]|LPT[0-9¹²³])([.]|$)' -or
            $null -eq $entry.size -or [decimal]$entry.size -lt 0 -or -not $entry.directory) {
            Fail 2 'Entrée du manifeste du modèle invalide.'
        }
        $destinations = @($entry.directory) + @($entry.copies | Where-Object { $_ })
        foreach ($destination in $destinations) {
            $directory = Full-Path ([string]$destination) $base
            $path = Join-Path $directory $name
            $item = Get-Item -LiteralPath $path -ErrorAction SilentlyContinue
            [pscustomobject]@{
                Path = $path; Disk = [IO.Path]::GetPathRoot($path)
                Valid = ($null -ne $item -and -not $item.PSIsContainer -and $item.Length -eq [long]$entry.size)
            }
        }
    }
}

function Check-Machine {
    if ($env:OS -ne 'Windows_NT') { Fail 3 'Windows 11 est requis pour ces opérations.' }
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    Add-Record 'Windows' $(if ([int]$os.BuildNumber -ge 22000) {'bon'} else {'à surveiller'}) ($os.Caption + ' ' + $os.BuildNumber) 'https://www.microsoft.com/windows/windows-11'
    $cpu = @(Get-CimInstance -ClassName Win32_Processor)
    foreach ($item in $cpu) { Add-Record 'Processeur' 'bon' ('{0} · {1} cœurs · {2} processeurs logiques' -f $item.Name, $item.NumberOfCores, $item.NumberOfLogicalProcessors) }
    $total = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
    $free = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    Add-Record 'Mémoire' $(if ($total -ge 60) {'bon'} else {'à surveiller'}) ('{0} Gio dont {1} Gio libres' -f $total, $free)
    foreach ($gpu in @(Get-CimInstance -ClassName Win32_VideoController)) {
        Add-Record 'Carte graphique' 'bon' ('{0} · pilote {1}' -f $gpu.Name, $gpu.DriverVersion) 'https://www.amd.com/en/support'
    }
    $vulkan = Join-Path $env:SystemRoot 'System32\vulkan-1.dll'
    if (Test-Path -LiteralPath $vulkan -PathType Leaf) { Add-Record 'Chargeur Vulkan' 'bon' $vulkan }
    else { Add-Record 'Chargeur Vulkan' 'absent' $vulkan 'https://www.amd.com/en/support'; $script:ExitCode = 3 }
    $tools = Get-Tools
    foreach ($entry in @(
        @('vs', 'Visual Studio Build Tools 2022', 'https://visualstudio.microsoft.com/downloads/'),
        @('cmake', 'CMake', 'https://cmake.org/download/'),
        @('ninja', 'Ninja', 'https://github.com/ninja-build/ninja/releases'),
        @('cargo', 'Rust et Cargo', 'https://www.rust-lang.org/tools/install'),
        @('glslc', 'Vulkan SDK et glslc', 'https://vulkan.lunarg.com/sdk/home')
    )) {
        $value = $tools[$entry[0]]
        if ($value) { Add-Record $entry[1] 'bon' $value }
        else { Add-Record $entry[1] 'absent' 'Introuvable.' $entry[2]; $script:ExitCode = 3 }
    }
    $rows = @(Get-ModelRows)
    $allDisks = @([IO.Path]::GetPathRoot($Root), [IO.Path]::GetPathRoot($InstallDir)) + @($rows | ForEach-Object {$_.Disk})
    foreach ($disk in ($allDisks | Select-Object -Unique)) {
        try {
            $drive = [IO.DriveInfo]::new($disk)
            Add-Record 'Espace disque' 'bon' ('{0}  {1:N2} Gio libres' -f $disk, ($drive.AvailableFreeSpace / 1GB))
        } catch { Add-Record 'Espace disque' 'à surveiller' $disk }
    }
    foreach ($row in $rows) {
        if ($row.Valid) { Add-Record 'Fichier du modèle' 'bon' $row.Path }
        else { Add-Record 'Fichier du modèle' 'absent' $row.Path; $script:ExitCode = 3 }
    }
}

function Run-Native([string]$Program, [string[]]$Arguments, [string]$Label) {
    $logRoot = Join-Path $Root 'build\logs'
    [void][IO.Directory]::CreateDirectory($logRoot)
    $log = Join-Path $logRoot ($Label + '.log')
    $localPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $code = 1
        & $Program @Arguments 2>&1 | ForEach-Object { $_.ToString() } | Out-File -LiteralPath $log -Encoding utf8 -Width 4096
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $localPreference }
    if ($code -ne 0) {
        $tail = (Get-Content -LiteralPath $log -Tail 16 -Encoding UTF8) -join [Environment]::NewLine
        Fail 1 ("{0} a quitté avec le code {1}. Journal {2}{3}{4}" -f $Label, $code, $log, [Environment]::NewLine, $tail)
    }
    Add-Record $Label 'bon' $log
}

function Import-Msvc([string]$Installation) {
    $script = Join-Path $Installation 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path -LiteralPath $script -PathType Leaf)) { Fail 3 'vcvars64.bat introuvable.' }
    $previous = [Environment]::GetEnvironmentVariable('KROLL_VCVARS', 'Process')
    [Environment]::SetEnvironmentVariable('KROLL_VCVARS', $script, 'Process')
    try {
        $variables = & $env:ComSpec /d /v:off /c 'call "%KROLL_VCVARS%" >nul && set'
        if ($LASTEXITCODE -ne 0) { Fail 1 'Impossible de charger l''environnement MSVC x64.' }
        foreach ($entry in $variables) {
            if ($entry -match '^([^=]+)=(.*)$' -and $Matches[1] -ne 'KROLL_VCVARS') {
                [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
            }
        }
    } finally { [Environment]::SetEnvironmentVariable('KROLL_VCVARS', $previous, 'Process') }
}

function With-Toolchain([bool]$Test) {
    $tools = Get-Tools
    foreach ($key in @('vs', 'cargo', 'cmake', 'ninja')) {
        if (-not $tools[$key]) { Fail 3 ("Outil absent : {0}." -f $key) }
    }
    if ($Test -and -not $tools.ctest) { Fail 3 'CTest introuvable.' }
    if (-not (Test-Path -LiteralPath (Join-Path $Root "engines\$Engine\CMakeLists.txt") -PathType Leaf)) { Fail 3 'CMakeLists.txt introuvable.' }
    $snapshot = [Environment]::GetEnvironmentVariables('Process')
    try {
        Import-Msvc $tools.vs
        # A Rust toolchain kept inside the project is only found through these two variables.
        foreach ($pair in @(@('RUSTUP_HOME', 'rustup'), @('CARGO_HOME', 'cargo'))) {
            $local = Join-Path $RustHome $pair[1]
            if (Test-Path -LiteralPath $local -PathType Container) { [Environment]::SetEnvironmentVariable($pair[0], $local, 'Process') }
        }
        $parallel = $Jobs
        if ($parallel -eq 0) {
            $parallel = [int](@(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum)[0].Sum)
            $parallel = [math]::Max(1, $parallel)
        }
        $build = Join-Path $Root "build\$Engine"
        $cargoBuild = Join-Path $Root 'build\cargo'
        Run-Native $tools.cmake @('-S', (Join-Path $Root "engines\$Engine"), '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
            "-DCMAKE_MAKE_PROGRAM=$($tools.ninja)", "-DENG_VULKAN_SDK=$VulkanSdk", '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded') 'cmake-config'
        Run-Native $tools.cmake @('--build', $build, '--parallel', [string]$parallel) 'cmake-build'
        if ($Test) { Run-Native $tools.ctest @('--test-dir', $build, '--output-on-failure', '--parallel', [string]$parallel) 'ctest' }
        foreach ($package in $script:Packages) {
            $manifest = Join-Path $Root ("rust\{0}\Cargo.toml" -f $package)
            if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) { Add-Record $package 'absent' 'Paquet ignoré.'; continue }
            $verb = if ($Test) {'test'} else {'build'}
            Run-Native $tools.cargo @($verb, '--release', '--locked', '--manifest-path', $manifest,
                '--target-dir', $cargoBuild, '--jobs', [string]$parallel) ("cargo-{0}-{1}" -f $verb, $package)
        }
    } finally {
        foreach ($key in [Environment]::GetEnvironmentVariables('Process').Keys) {
            if (-not $snapshot.Contains($key)) { [Environment]::SetEnvironmentVariable($key, $null, 'Process') }
        }
        foreach ($key in $snapshot.Keys) { [Environment]::SetEnvironmentVariable($key, [string]$snapshot[$key], 'Process') }
    }
}

function Assert-PlainPath([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { Fail 2 ("Lien refusé : {0}" -f $Path) }
    }
}

function Get-Sha([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Put-CheckedFile([string]$Source, [string]$Destination) {
    Assert-PlainPath $Destination
    $temp = $Destination + '.kroll-' + [Guid]::NewGuid().ToString('N')
    try {
        [IO.File]::Copy($Source, $temp, $false)
        $sha = Get-Sha $Source
        if ((Get-Sha $temp) -ne $sha) { Fail 1 ("Copie non vérifiée : {0}" -f $Destination) }
        if ([IO.File]::Exists($Destination)) { [IO.File]::Replace($temp, $Destination, [NullString]::Value) }
        else { [IO.File]::Move($temp, $Destination) }
        return $sha
    } finally {
        if (Test-Path -LiteralPath $temp -PathType Leaf) { Remove-Item -LiteralPath $temp }
    }
}

function Install-Engine {
    if (-not (Test-Path -LiteralPath (Join-Path $Root 'rust\host\Cargo.toml') -PathType Leaf)) { Fail 3 'Paquet host absent.' }
    Assert-PlainPath $InstallDir
    $targetEngine = Join-Path $InstallDir 'kroll-engine.exe'
    foreach ($process in @(Get-Process -Name 'kroll-engine' -ErrorAction SilentlyContinue)) {
        if (-not $process.Path -or [string]::Equals($process.Path, $targetEngine, [StringComparison]::OrdinalIgnoreCase)) {
            Fail 1 'Le moteur installé est en cours d''exécution.'
        }
    }
    $sources = [ordered]@{}
    foreach ($binary in $script:Binaries) {
        $source = if ($binary -eq 'eng_core.dll') { Join-Path $Root "build\$Engine\$($script:Cores[$Engine])" }
        else { Join-Path $Root "build\cargo\release\$binary" }
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { Fail 3 ("Binaire manquant : {0}" -f $source) }
        $sources[$binary] = $source
    }
    $installManifest = Join-Path $InstallDir 'install-manifest.json'
    if (Test-Path -LiteralPath $installManifest) { [void](Read-InstallManifest) }
    [void][IO.Directory]::CreateDirectory($InstallDir)
    $config = Join-Path $InstallDir 'config'
    Assert-PlainPath $config
    [void][IO.Directory]::CreateDirectory($config)
    $rows = [System.Collections.Generic.List[object]]::new()
    foreach ($binary in $sources.Keys) {
        $destination = Join-Path $InstallDir $binary
        $sha = Put-CheckedFile $sources[$binary] $destination
        $rows.Add([ordered]@{ path = $binary; size = (Get-Item -LiteralPath $destination).Length; sha256 = $sha })
        Add-Record $binary 'bon' $destination
    }
    $sourceConfig = Join-Path $Root 'config'
    if (Test-Path -LiteralPath $sourceConfig -PathType Container) {
        foreach ($file in Get-ChildItem -LiteralPath $sourceConfig -File) {
            $dest = Join-Path $config $file.Name
            Assert-PlainPath $dest
            if (Test-Path -LiteralPath $dest) { Add-Record 'Configuration' 'conservé' $dest; continue }
            $sha = Put-CheckedFile $file.FullName $dest
            $rows.Add([ordered]@{ path = ('config/' + $file.Name); size = $file.Length; sha256 = $sha })
        }
    }
    $temp = $installManifest + '.kroll-' + [Guid]::NewGuid().ToString('N')
    try {
        [IO.File]::WriteAllText($temp, ([ordered]@{ version = 1; files = $rows } | ConvertTo-Json -Depth 6), [Text.UTF8Encoding]::new($true))
        if ([IO.File]::Exists($installManifest)) { [IO.File]::Replace($temp, $installManifest, [NullString]::Value) }
        else { [IO.File]::Move($temp, $installManifest) }
    } finally {
        if (Test-Path -LiteralPath $temp -PathType Leaf) { Remove-Item -LiteralPath $temp }
    }
}

function Read-InstallManifest {
    $path = Join-Path $InstallDir 'install-manifest.json'
    Assert-PlainPath $path
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { Fail 3 'Manifeste d''installation absent.' }
    try { $parsed = Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { Fail 2 'Manifeste d''installation illisible.' }
    if ($parsed.version -ne 1 -or $null -eq $parsed.files) { Fail 2 'Version de manifeste d''installation invalide.' }
    $seen = @{}
    foreach ($entry in $parsed.files) {
        $relative = [string]$entry.path
        $validConfig = $relative -match '^config/[^\\/:*?"<>|\x00-\x1f]+$' -and $relative -notmatch '\.\.|[ .]$'
        if (($relative -notin $script:Binaries -and -not $validConfig) -or $seen.ContainsKey($relative) -or
            $entry.sha256 -notmatch '^[A-Fa-f0-9]{64}$' -or $null -eq $entry.size -or [long]$entry.size -lt 0) {
            Fail 2 'Chemin ou empreinte de manifeste d''installation invalide.'
        }
        $seen[$relative] = $true
    }
    return $parsed
}

function Uninstall-Engine {
    Assert-PlainPath $InstallDir
    $manifest = Read-InstallManifest
    $modelRows = @(Get-ModelRows)
    foreach ($entry in $manifest.files) {
        if ($entry.path -notin $script:Binaries) { continue }
        $dest = Join-Path $InstallDir $entry.path
        Assert-PlainPath $dest
    }
    foreach ($entry in $manifest.files) {
        $dest = Join-Path $InstallDir $entry.path
        if ($entry.path -notin $script:Binaries) { Add-Record 'Configuration' 'conservé' $dest; continue }
        if (-not (Test-Path -LiteralPath $dest -PathType Leaf)) { continue }
        if ((Get-Sha $dest) -ne $entry.sha256) { Add-Record 'Fichier modifié' 'conservé' $dest; continue }
        Remove-Item -LiteralPath $dest
        Add-Record 'Fichier installé' 'retiré' $dest
    }
    Remove-Item -LiteralPath (Join-Path $InstallDir 'install-manifest.json')
    foreach ($item in Get-ChildItem -LiteralPath $InstallDir -Force) { Add-Record 'Contenu restant' 'conservé' $item.FullName }
    foreach ($row in $modelRows) { Add-Record 'Modèle' 'conservé' $row.Path }
}

function Launch-Engine {
    $engine = Join-Path $InstallDir 'kroll-engine.exe'
    $ui = Join-Path $InstallDir 'eng-ui.exe'
    $config = Join-Path $InstallDir 'config\engine.json'
    foreach ($file in @($engine, $config) + $(if (-not $NoUi) {@($ui)} else {@()})) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { Fail 3 ("Fichier requis : {0}" -f $file) }
    }
    $data = Get-Content -LiteralPath $config -Raw -Encoding UTF8 | ConvertFrom-Json
    $parsed = $null
    if (-not [Uri]::TryCreate(('http://' + $data.listen), [UriKind]::Absolute, [ref]$parsed) -or
        -not $parsed.IsLoopback -or $parsed.UserInfo -or $parsed.AbsolutePath -ne '/' -or $parsed.Query -or $parsed.Fragment) {
        Fail 2 'Adresse d''écoute locale requise pour le lancement.'
    }
    $script:StartedServer = Start-Process -FilePath $engine -ArgumentList @('serve') -WorkingDirectory $InstallDir -PassThru
    $deadline = [DateTime]::UtcNow.AddSeconds(35)
    $ready = $false
    while ([DateTime]::UtcNow -lt $deadline) {
        $script:StartedServer.Refresh()
        if ($script:StartedServer.HasExited) { Fail 1 'Le moteur a quitté avant d''être joignable.' }
        try {
            $reply = Invoke-WebRequest -UseBasicParsing -Uri ([Uri]::new($parsed, '/health')) -TimeoutSec 2
            $ready = $reply.StatusCode -eq 200
        } catch {
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 503) { $ready = $true }
        }
        if ($ready) { break }
        Start-Sleep -Milliseconds 250
    }
    if (-not $ready) { Fail 1 'Le moteur ne répond pas sur /health.' }
    if (-not $NoUi) { Start-Process -FilePath $ui -ArgumentList @('--url', $parsed.GetLeftPart([UriPartial]::Authority)) -WorkingDirectory $InstallDir }
    Add-Record 'Moteur' 'bon' ($parsed.GetLeftPart([UriPartial]::Authority))
}

try {
    if ($Action -notin @('Check', 'Build', 'Test', 'Install', 'Launch', 'Uninstall') -or $Jobs -lt 0) {
        Fail 2 'Utilisation : -Action Check|Build|Test|Install|Launch|Uninstall.'
    }
    if (-not $script:Cores.ContainsKey($Engine)) { Fail 2 'Moteur inconnu : -Engine nemochonk|deepseek.' }
    $current = (Get-Location).ProviderPath
    if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }
    $Root = Full-Path $Root $current
    if (-not $InstallDir) { $InstallDir = Join-Path $Root 'dist' }
    $InstallDir = Full-Path $InstallDir $current
    if (-not $RustHome) { $RustHome = Join-Path $Root 'toolchain' }
    if ($ModelManifest) { $ModelManifest = Full-Path $ModelManifest $current }
    if ($WhatIf -and $Action -ne 'Check') {
        $detail = switch ($Action) {
            'Build' { "Configurer et compiler C++ et Rust sous $Root\build." }
            'Test' { "Compiler et tester C++ et Rust sous $Root\build." }
            'Install' { "Vérifier et installer la distribution sous $InstallDir." }
            'Launch' { "Démarrer le moteur installé sous $InstallDir." }
            'Uninstall' { "Retirer les binaires intacts déclarés sous $InstallDir." }
        }
        Add-Record $Action 'simulation' $detail
    } else {
        switch ($Action) {
            'Check' { Check-Machine }
            'Build' { With-Toolchain $false }
            'Test' { With-Toolchain $true }
            'Install' { Install-Engine }
            'Launch' { Launch-Engine }
            'Uninstall' { Uninstall-Engine }
        }
    }
} catch {
    if ($script:ExitCode -eq 0) { $script:ExitCode = 1 }
    Add-Record $Action 'échec' $_.Exception.Message
}
if ($Json) {
    [ordered]@{ action = $Action; code = $script:ExitCode; resultats = $script:Records } | ConvertTo-Json -Depth 8
}
exit $script:ExitCode
