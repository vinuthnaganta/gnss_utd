param(
    [string]$PythonExecutable = ""
)

$ErrorActionPreference = "Stop"
$rootDirectory = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$codeDirectory = Join-Path $PSScriptRoot "code"
$pythonArguments = @()

if (-not $PythonExecutable) {
    $virtualEnvironmentPython = Join-Path $rootDirectory ".venv\Scripts\python.exe"
    if (Test-Path $virtualEnvironmentPython) {
        $PythonExecutable = $virtualEnvironmentPython
    } else {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $launcher) {
            throw "Python 3.14 was not found. Install Python or create the project .venv."
        }
        $PythonExecutable = $launcher.Source
        $pythonArguments = @("-3.14")
    }
}

function Invoke-PipelineStep {
    param(
        [string]$ScriptName,
        [string[]]$ScriptArguments = @()
    )

    $scriptPath = Join-Path $codeDirectory $ScriptName
    Write-Host "Running $ScriptName"
    & $PythonExecutable @pythonArguments $scriptPath @ScriptArguments
    if ($LASTEXITCODE -ne 0) {
        throw "$ScriptName failed with exit code $LASTEXITCODE."
    }
}

Invoke-PipelineStep "parser.py"
Invoke-PipelineStep "skyplot_baseline.py"
Invoke-PipelineStep "make_labels.py" @("--version", "v2")
Invoke-PipelineStep "shadow_table.py" @("--version", "v2")
Invoke-PipelineStep "event_aligned.py" @("--version", "v2")
Invoke-PipelineStep "detector_pipeline.py" @("--label-version", "v2", "--output-version", "v2")
