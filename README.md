# ParityAttention

Notebook-based experiments accompanying the **ParityAttention** paper on time-series forecasting.

This repository contains training, evaluation, baseline comparison, and ablation notebooks for the ETT datasets. This README focuses on setting up the environment and running those notebooks.

**Naming in the implementation:** the forecasting model is implemented as `ParityFormer`, and its attention component is implemented as `ParityAttentionBlock`. These names also appear in saved checkpoints and result files.

## Available Notebooks

| Notebook | Dataset | Prediction horizons | Seeds | Purpose |
|---|---|---|---|---|
| [Train_ETTh1.ipynb](Train_ETTh1.ipynb) | ETTh1 | 96, 192, 336, 720 | 0–10 | Main experiments and baseline comparisons |
| [Train_ETTh2.ipynb](Train_ETTh2.ipynb) | ETTh2 | 96, 192, 336, 720 | 0–10 | Main experiments and baseline comparisons |
| [Train_ETTm1.ipynb](Train_ETTm1.ipynb) | ETTm1 | 96, 192, 336, 720 | 0–10 | Main experiments and baseline comparisons |
| [Train_ETTm2.ipynb](Train_ETTm2.ipynb) | ETTm2 | 96, 192, 336, 720 | 0–10 | Main experiments and baseline comparisons |
| [Train_ETTh1 - abl.ipynb](Train_ETTh1%20-%20abl.ipynb) | ETTh1 | 96, 720 | 0–5 | Ablation experiments |
| [Train_ETTm2 - abl.ipynb](Train_ETTm2%20-%20abl.ipynb) | ETTm2 | 96, 720 | 0–5 | Ablation experiments |

Each notebook contains its own experiment configuration and custom model implementation.

The experiments use the **OT** column as a univariate input and prediction target. Prediction horizons and lookback lengths are measured in time steps.

## 1. Local Setup

### Clone the repository

```bash
git clone https://github.com/mahan100/ParityFormer.git
cd ParityFormer
```

### Prepare a Python environment

Using an isolated environment is recommended:

```bash
python -m venv .venv
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install PyTorch with a build appropriate for your CPU or CUDA environment.

The notebooks use PyTorch for model training and Time-Series-Library for baseline experiments. Their setup code also includes additional packages for preprocessing, visualization, and reporting.

A local setup can be prepared with:

```bash
python -m pip install --upgrade pip
python -m pip install jupyterlab ipykernel
python -m pip install numpy pandas scikit-learn scipy statsmodels
python -m pip install matplotlib seaborn plotly tqdm requests python-docx
python -m pip install patool sktime reformer-pytorch tensorflow
```

If `Time-Series-Library-main` is not already present, clone it:

```bash
git clone https://github.com/thuml/Time-Series-Library.git Time-Series-Library-main
```

Install its dependencies in the same environment:

```bash
python -m pip install -r Time-Series-Library-main/requirements.txt
```

The notebooks do not pin a Python version, PyTorch version, CUDA version, or dependency set. The commands above are setup guidance, not a version-locked environment specification.

### Launch Jupyter

```bash
jupyter lab
```

Open the notebook for the desired dataset and select the Python environment where the dependencies were installed.

### Set the project directory

In the **Install & Import** section, replace the author-specific default:

```python
PROJECT_ROOT = '/mnt/d/Project/ParityFormer'
```

with the absolute path to your local repository, for example:

```python
PROJECT_ROOT = '/home/user/ParityFormer'
```

The setup cell changes the working directory to this path. Data, baseline code, and results are located relative to it.

## 2. Google Colab Setup

1. Open the desired notebook in Google Colab.
2. Select a GPU runtime for the complete experiment workflow.
3. Review the configuration in **Install & Import**.
4. Run the setup cell and authorize Google Drive access.
5. Wait for dependency installation, data download, and baseline-library setup to finish.
6. Execute the remaining sections in order.

The Colab branch uses:

```text
/content/drive/MyDrive/ParityFormer
```

as the project root. Edit `drive_folder` in the setup cell if you want to use another Drive location.

The setup code installs dependencies and clones Time-Series-Library when the corresponding directory is missing. If Colab requests a runtime restart after installation, restart the runtime and rerun the setup section before continuing.

## 3. Data

Each notebook downloads its dataset from the ETT repository when the expected CSV is missing:

```text
https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{Dataset_Name}.csv
```

The expected directory structure is:

```text
ParityFormer/
├── Train_ETTh1.ipynb
├── Train_ETTh2.ipynb
├── Train_ETTm1.ipynb
├── Train_ETTm2.ipynb
├── Train_ETTh1 - abl.ipynb
├── Train_ETTm2 - abl.ipynb
├── data/
│   └── raw/
│       ├── ETTh1/
│       │   └── ETTh1.csv
│       ├── ETTh2/
│       │   └── ETTh2.csv
│       ├── ETTm1/
│       │   └── ETTm1.csv
│       └── ETTm2/
│           └── ETTm2.csv
├── Time-Series-Library-main/
└── results/
```

Only the selected notebook's dataset needs to be present. If automatic download fails, place the CSV manually at:

```text
data/raw/<Dataset_Name>/<Dataset_Name>.csv
```

### Custom data-loader behavior

The custom loader:

- selects only the `OT` column;
- splits the series chronologically;
- fits `StandardScaler` on the training split only;
- applies that scaler to validation and test splits;
- creates sliding windows independently within each split.

| Dataset family | Training observations | Validation observations | Test observations |
|---|---:|---:|---:|
| ETTh | 8,640 | 2,880 | 2,880 |
| ETTm | 34,560 | 11,520 | 11,520 |

Rows beyond these configured split totals are not used by the custom loader. Validation and test windows do not borrow context from the preceding split.

## 4. Running the Main Experiments

Open one of the four main notebooks and execute the sections from top to bottom.

| Section | Action |
|---|---|
| **Install & Import** | Configure the experiment, prepare paths, install dependencies where implemented, and download data. |
| **Data Loader** | Define preprocessing and sliding-window functions. |
| **Tslib Baseline Models** | Train and evaluate the enabled baseline models. |
| **ParityFormer** | Define, train, validate, and evaluate the custom model. |
| **Compare** | Run the comparison and reporting code. |

The executable cells are at zero-based indices **1 → 3 → 5 → 7 → 9**.

For the full comparison workflow, run all sections in order in a fresh kernel. Later sections use objects and artifacts created earlier.

### Default configuration

```python
LOOKBACK = 336
HORIZONS = [96, 192, 336, 720]
SEEDS = list(range(11))

EPOCHS = 40
BATCH_SIZE = 16
LR = 1e-4
DROPOUT = 0.1
D_MODEL = 16
```

Each main notebook covers four prediction horizons and eleven seeds.

### Small execution check

Before launching the full experiment grid, you can temporarily reduce the configuration:

```python
HORIZONS = [96]
SEEDS = [0]
EPOCHS = 2
```

Apply these changes before running the training sections, and inspect those sections for any subsequent reassignment of the same settings.

This reduced configuration is intended to check setup and execution. It does not reproduce the full experimental protocol. Use a separate project/output location for trial runs to keep their artifacts separate from full experiments.

### Custom-model settings

The `Parity_cfg` dictionary in the model section specifies horizon-dependent settings:

| Horizon | Model dimension | Heads | Encoder layers | Patch length | Stride |
|---:|---:|---:|---:|---:|---:|
| 96 | 16 | 4 | 6 | 16 | 8 |
| 192 | 16 | 4 | 6 | 8 | 4 |
| 336 | 16 | 4 | 6 | 4 | 2 |
| 720 | 16 | 4 | 6 | 4 | 2 |

The custom training loop uses:

- Adam optimization;
- MSE loss;
- cosine learning-rate scheduling;
- gradient clipping with maximum norm `1.0`;
- best-validation checkpoint selection;
- early stopping after 15 epochs without validation improvement.

### Baselines

The enabled baseline models are:

```python
models = ['PatchTST', 'TimesNet', 'DLinear']
```

They are loaded from `Time-Series-Library-main`. Additional model names appear in commented configuration, but are not enabled by default.

The baseline section launches training and then locates checkpoints for evaluation. Check its output for successful training and checkpoint discovery before using the comparison results.

## 5. Running Ablation Experiments

Open either:

- `Train_ETTh1 - abl.ipynb`
- `Train_ETTm2 - abl.ipynb`

Run the sections in order:

```text
Install & Import → Data Loader → Tslib Baseline Models → ParityFormer
```

The executable cells are at zero-based indices **1 → 3 → 5 → 7**.

The default ablation experiment grid is:

```python
HORIZONS = [96, 720]
SEEDS = list(range(6))
```

Inside the **ParityFormer** section, the default selection is:

```python
ABLATIONS_TO_RUN = [
    'full',
    'no_fixed_key',
    'feature_only',
    'patch_only'
]
```

The registry also defines:

```python
'no_temp'
'no_scale'
'headmix_sum'
```

Add these names to `ABLATIONS_TO_RUN` before executing the model cell if you want to run those additional variants.

| Variant | Configuration change |
|---|---|
| `full` | Reference configuration with alternating softmax and `key_mode='fixed'` |
| `no_fixed_key` | Sets `key_mode='learned'` |
| `feature_only` | Uses feature-axis softmax in every encoder layer |
| `patch_only` | Uses patch-axis softmax in every encoder layer |
| `no_temp` | Disables learnable temperature |
| `no_scale` | Sets `scale_mode='none'` |
| `headmix_sum` | Sets `head_mix='sum'` |

These labels refer to the configuration options implemented in the notebooks.

## 6. Results and Checkpoints

### Main experiments

Baseline metric files and main experiment outputs are written under:

```text
results/<Dataset_Name>_baselines/
```

Example artifacts include:

```text
<Model>_<Dataset_Name>_<horizon>_seed<seed>.npy
all_models_<Dataset_Name>_results.json
<Dataset_Name>_full_metrics_log.json
ParityFormer_<Dataset_Name>_<horizon>_training.png
```

Baseline checkpoints are located under:

```text
Time-Series-Library-main/checkpoints/
```

### Ablation experiments

Custom-model ablation outputs are written under:

```text
results/<Dataset_Name>_baselines_abl/
```

Artifact naming patterns include:

```text
best_model_h<horizon>_s<seed>_<abl_tag>.pth
ParityFormer_<Dataset_Name>_<horizon>_seed<seed>_<abl_tag>.npy
ParityFormer<Dataset_Name>_validation_<GLOBAL_ABL_TAG>.json
ParityFormer<Dataset_Name>_results_<abl_tag>.json
ParityFormer<Dataset_Name>_params_<abl_tag>.json
ParityFormer_<Dataset_Name>_ablation_results.docx
```

The baseline section of an ablation notebook still uses the dataset's baseline results directory.

Some report-generation paths may skip an existing report. When rerunning experiments with changed settings, check output filenames and report timestamps.

### Reported metrics

The evaluation code includes:

- mean squared error (MSE);
- mean absolute error (MAE);
- RMSSE-style error normalized by a training seasonal-naive reference;
- mean directional accuracy (MDA);
- Spearman correlation;
- Pearson correlation;
- trainable parameter count.

The seasonal reference period is 24 steps for ETTh and 96 steps for ETTm. Pearson and Spearman correlations are computed over flattened prediction and target arrays.

## 7. Troubleshooting

### Incorrect paths or missing files

Update `PROJECT_ROOT` for local execution, or `drive_folder` for Colab. Rerun the setup cell so that derived paths are updated.

### Missing Python packages

Install packages in the environment used by the active Jupyter kernel. The local setup branch does not perform all of the installations included in the Colab branch.

### CPU-only execution

The custom model selects CUDA when available and otherwise falls back to CPU.

The baseline configuration requests GPU execution. For CPU-only baseline experiments, review and adjust the GPU arguments in the baseline section and the corresponding TSLib invocation.

### Missing baseline checkpoints or NaN metrics

The evaluator may return NaN metrics when a baseline checkpoint cannot be found. A saved metric file alone does not establish that evaluation succeeded.

Check:

1. the baseline training subprocess output;
2. the checkpoint directory;
3. the model, dataset, horizon, seed, and model-dimension settings used in checkpoint matching.

### GPU memory limitations

Reduce `BATCH_SIZE` for an exploratory run and record the change. Restore the intended configuration when running the full experimental protocol.

### Errors after running cells out of order

Restart the kernel and execute the notebook from the setup section onward. The notebooks maintain shared state between cells.

## 8. Reproducibility Notes

The notebooks set random seeds for Python, NumPy, and PyTorch and configure deterministic cuDNN behavior. Exact numerical agreement can still depend on the software and hardware environment.

For a reproducible experiment record, retain:

- this repository's commit;
- the Time-Series-Library commit;
- Python, PyTorch, CUDA, and dependency versions;
- the notebook configuration and selected seeds;
- training logs, checkpoints, and metric files.

When the baseline library is absent, the setup code clones its current upstream version without pinning a commit. Record the version used for your experiments.

## Acknowledgments

The experiments use the ETT datasets and baseline implementations from Time-Series-Library.
