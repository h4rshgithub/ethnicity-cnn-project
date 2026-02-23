# Ethnicity Classification Using Efficient CNN Models

This project is a college-friendly implementation inspired by:
**"Classification of Ethnicity Using Efficient CNN Models on MORPH and FERET Datasets Based on Face Biometrics"**  
DOI: `10.3390/app13127288`

## What You Can Submit

- Working code for training and testing two models (`model_a`, `model_b`)
- Center-face preprocessing pipeline (core idea from the paper)
- Metrics: accuracy, precision, recall, F1, confusion matrix
- Report draft and viva questions in `docs/`

## Project Structure

```text
ethnicity-cnn-project/
  configs/
    default.yaml
  data/
    .gitkeep
  docs/
    report_draft.md
    viva_notes.md
  outputs/
    .gitkeep
  src/
    dataset.py
    evaluate.py
    infer.py
    models.py
    train.py
    utils.py
  .gitignore
  requirements.txt
```

## Dataset Layout (Expected)

Place prepared data like this:

```text
data/
  train/
    class_0/
    class_1/
    class_2/
    class_3/
  val/
    class_0/
    class_1/
    class_2/
    class_3/
  test/
    class_0/
    class_1/
    class_2/
    class_3/
```

Use the class labels from your cleaned MORPH/FERET split.  
Do not commit raw datasets.

## Quick Start

1. Create environment and install packages:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Train Model A:

```powershell
python src/train.py --config configs/default.yaml --model model_a
```

3. Train Model B:

```powershell
python src/train.py --config configs/default.yaml --model model_b
```

4. Evaluate:

```powershell
python src/evaluate.py --config configs/default.yaml --model model_b
```

5. Run single-image inference:

```powershell
python src/infer.py --weights outputs/model_b_best.pt --image path\to\face.jpg
```

## Prepare Real Dataset (Recommended)

If you have real images + labels in a CSV, use:

```powershell
python scripts/prepare_real_data.py --csv path\to\labels.csv --images-root path\to\images --clear-data-root
```

CSV columns required:
- `image`: image path (absolute or relative to `--images-root`)
- `label`: class label text (for example: `Asian`, `Black`, `Hispanic`, `White`)
- optional `split`: `train` / `val` / `test`

If `split` is missing, the script creates stratified train/val/test splits automatically.

The script will:
- create `data/train|val|test/<label>/...`
- update `configs/default.yaml` with correct `num_classes` and `class_names`

## One-Command Run

For full automated run (setup + train + evaluate):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1
```

For end-to-end smoke test with generated dummy data:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_all.ps1 -UseDummyData
```

## Mapping to Paper

- Paper idea: efficient CNN-based ethnicity classification.
- This project keeps two models:
  - `model_a`: lightweight custom CNN baseline
  - `model_b`: transfer-learning efficient backbone (EfficientNet-B0)
- Core preprocessing:
  - central crop to mimic paper focus on center-face region
  - resize, normalize, augmentation

## Ethics and Academic Notes

- Treat this project as an academic reproduction exercise.
- Include bias, fairness, and privacy limitations in your report.
- Verify your institute's policy before deploying any biometric model.
