param(
    [string]$Config = "configs/default.yaml",
    [switch]$UseDummyData
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -m venv .venv
}

& .\.venv\Scripts\python -m pip install -r requirements.txt

if ($UseDummyData) {
    & .\.venv\Scripts\python scripts/create_dummy_data.py
    $Config = "configs/smoke.yaml"
}

$classNamesRaw = & .\.venv\Scripts\python -c "import yaml; cfg=yaml.safe_load(open('$Config','r',encoding='utf-8')); print('\n'.join(cfg.get('class_names',[])))"
if (-not $classNamesRaw) {
    throw "No class_names found in config: $Config"
}
$classNames = $classNamesRaw -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 }

$required = @()
foreach ($split in @("train", "val", "test")) {
    foreach ($cls in $classNames) {
        $required += "data\$split\$cls"
    }
}

foreach ($p in $required) {
    if (-not (Test-Path $p)) {
        throw "Missing required folder: $p"
    }
}

& .\.venv\Scripts\python src/train.py --config $Config --model model_a
& .\.venv\Scripts\python src/train.py --config $Config --model model_b
& .\.venv\Scripts\python src/evaluate.py --config $Config --model model_a
& .\.venv\Scripts\python src/evaluate.py --config $Config --model model_b

Write-Host ""
Write-Host "Done. Check outputs/ for checkpoints and confusion matrices."
