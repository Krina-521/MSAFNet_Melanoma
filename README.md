# MSAFNet Melanoma - Advanced Nuclei Segmentation

Multi-Scale Attention Fusion Network for melanoma histopathology nuclei segmentation. Target: **Dice Score ≥ 0.95**.

## Project Structure

```
MSAFNet_Melanoma/
├── config/
│   └── config.yaml      # Training configuration
├── manifest.json        # Project metadata
├── train.py             # Main training script (converted from .ipynb)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## Steps: How to Set Up and Run

### Step 1: Create the Project Folder

The project folder `MSAFNet_Melanoma` is already created. If starting fresh:

```powershell
mkdir MSAFNet_Melanoma
cd MSAFNet_Melanoma
```

### Step 2: Create a Virtual Environment (Recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Convert .ipynb to .py (Optional - Already Done)

If you need to convert a different notebook:

```powershell
pip install jupyter nbconvert
jupyter nbconvert --to script "path/to/your-notebook.ipynb" --output train
```

Or manually copy the code from cells into `train.py`.

### Step 5: Configure Paths

Edit `config/config.yaml` and set your dataset paths under the `paths` section:

```yaml
paths:
  images_dir: "C:/path/to/your/images"
  annotations_dir: "C:/path/to/your/masks"
  output_dir: "output/MSAFNet"
```

Or edit `train.py` and update the paths in `main()`.

### Step 6: Place Your Data

Ensure your dataset has:
- **Images**: `.png`, `.jpg`, `.tif`, etc.
- **Annotations**: `.geojson`, `.json`, or mask images matching image filenames

Example structure:
```
data/
├── images/
│   ├── nuclei_primary_roi_001.tif
│   └── ...
└── masks/
    ├── nuclei_primary_roi_001.geojson
    └── ...
```

### Step 7: Run Training

```powershell
cd MSAFNet_Melanoma
python train.py
```

---

## Configuration (config.yaml)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `training.epochs` | Number of epochs | 100 |
| `training.batch_size` | Batch size | 8 |
| `training.learning_rate` | Learning rate | 0.0001 |
| `training.n_folds` | Cross-validation folds | 5 |
| `training.patch_size` | Input patch size | 256 |
| `inference.use_tta` | Test-time augmentation | true |

---

## Manifest (manifest.json)

Contains project metadata: name, version, features, nuclei classes, and entry points.

---

## Using the Source .ipynb from WhatsApp

If your notebook is at:
```
C:\Users\ADMIN\AppData\Local\Packages\5319275A.WhatsAppDesktop_cv1g1gvanyjgm\LocalState\sessions\4F3B8E21C8C98A8B6F102D4E14997C8F6DC9B6A4\transfers\2026-08\msafnet-foreground-modified.ipynb
```

1. Copy it into `MSAFNet_Melanoma/`:
   ```powershell
   Copy-Item "C:\Users\ADMIN\AppData\Local\Packages\5319275A.WhatsAppDesktop_cv1g1gvanyjgm\LocalState\sessions\4F3B8E21C8C98A8B6F102D4E14997C8F6DC9B6A4\transfers\2026-08\msafnet-foreground-modified.ipynb" -Destination "MSAFNet_Melanoma\"
   ```

2. Convert to .py (after installing jupyter):
   ```powershell
   jupyter nbconvert --to script msafnet-foreground-modified.ipynb --output train_from_notebook
   ```

3. Use the generated `train_from_notebook.py` or merge its logic into `train.py`.

---

## Quick Reference

| Task | Command |
|------|---------|
| Create venv | `python -m venv .venv` |
| Activate venv | `.\.venv\Scripts\Activate.ps1` |
| Install deps | `pip install -r requirements.txt` |
| Run training | `python train.py` |
| Convert notebook | `jupyter nbconvert --to script notebook.ipynb --output name` |
