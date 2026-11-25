$ErrorActionPreference = 'Stop'
$root = '.private/experiments/round6'
$python = '.\.venv\Scripts\python.exe'

function Wait-Manifest([string] $dir, [string[]] $names) {
    $watcher = [IO.FileSystemWatcher]::new([IO.Path]::GetFullPath($dir))
    try {
        $deadline = [DateTime]::UtcNow.AddHours(2)
        while (-not ($names | Where-Object { Test-Path -LiteralPath (Join-Path $dir $_) })) {
            if ([DateTime]::UtcNow -gt $deadline) { throw "Timed out waiting for $dir" }
            [void] $watcher.WaitForChanged([IO.WatcherChangeTypes]::All, 30000)
        }
    } finally { $watcher.Dispose() }
}

Wait-Manifest "$root/agent_a" @('DEVELOPMENT.json')
Wait-Manifest "$root/agent_b" @('DEVELOPMENT.json','DONE.json')
if (-not (Test-Path "$root/agent_a/integration/frozen.json")) {
    & $python -B -m train.agent_a.round6.integrate freeze
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $python -B -m train.agent_a.round6.run final
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python -B -m train.agent_a.round6.integrate report
exit $LASTEXITCODE
