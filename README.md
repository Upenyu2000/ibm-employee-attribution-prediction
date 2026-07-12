# IBM Employee Attrition Prediction

## PeoplePulse Attrition Intelligence

PeoplePulse is a standalone Windows desktop HR analytics platform built around the **IBM HR Analytics Employee Attrition & Performance** dataset. It combines workforce exploration, explainable machine learning, individual what-if analysis and batch scoring in one usable GUI.

A curated colour palette is selected randomly on every launch, so sessions can use violet, blue, orange, emerald, rose or cyan styling while maintaining readable contrast.

> The IBM dataset is fictional. Predictions are decision-support signals for education and responsible prototyping, not evidence that an employee intends to leave.

![PeoplePulse dashboard](docs/images/dashboard-violet.png)

## Application features

- Executive dashboard with attrition, overtime, income and tenure KPIs.
- Workforce explorer with department, role, travel, gender and overtime filters.
- Explainable individual attrition-risk prediction.
- Supportive what-if retention scenario comparison.
- Batch CSV scoring and prioritised export.
- Hold-out model metrics and global coefficient visualisation.
- Bundled 1,470-row IBM dataset with schema validation.
- Automatic Kaggle download with GitHub and jsDelivr fallbacks.
- Clearly labelled synthetic offline fallback data.
- Six randomly selected, contrast-safe application colour themes.
- Windows portable build and installer workflow.

## Repository

```text
https://github.com/Upenyu2000/ibm-employee-attribution-prediction
```

The GitHub repository contains `attribution` in its name, while the analytical target and application correctly use the HR term **attrition**.

## Dataset

- Kaggle: `pavansubhasht/ibm-hr-analytics-attrition-dataset`
- File: `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- Size: 1,470 records and 35 columns
- Target: `Attrition`
- Nature: fictional employee data for analytics and demonstration

The real CSV is included in the repository and packaged Windows build. The Data Management workspace can also download or import a replacement copy. PeoplePulse validates the schema and row count before using it.

## Random colour themes

PeoplePulse chooses one curated palette per launch:

- Violet Pulse
- Ocean Blue
- Sunset Orange
- Emerald Night
- Rose Quartz
- Electric Cyan

To keep a fixed palette for screenshots or demonstrations, set `PEOPLEPULSE_THEME` before launching:

```powershell
$env:PEOPLEPULSE_THEME = "Ocean Blue"
python main.py
```

## Windows setup

```powershell
git clone https://github.com/Upenyu2000/ibm-employee-attribution-prediction.git
cd ibm-employee-attribution-prediction
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\install_windows.ps1
.\run_windows.bat
```

To run directly with Python:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

## Build the Windows application

```powershell
.\scripts\build_windows.ps1
```

The GitHub Actions workflow creates:

- `PeoplePulse-Windows-x64.zip`
- `PeoplePulse-Setup-x64.exe`

## Model design

PeoplePulse trains a class-weighted logistic regression model. Numeric values are median-imputed and standardised; categorical values are mode-imputed and one-hot encoded. A stratified 25% hold-out set is used for accuracy, precision, recall, F1 and ROC AUC reporting.

Logistic regression was selected because it is fast, reproducible and easier to explain than a black-box ensemble. The interface exposes the strongest per-record contributions and global coefficients.

## Project structure

```text
peoplepulse/               Data, analytics, model and GUI code
data/                      IBM dataset, synthetic fallback and metadata
docs/                      User guide, model card and data dictionary
scripts/                   Dataset, setup and Windows build utilities
tests/                     Automated tests
installer/                 Inno Setup installer definition
.github/workflows/         Windows CI and packaging
```

## Responsible use

This project must not be used for adverse employment action. A real workforce deployment requires legal review, data-protection assessment, fairness testing, employee consultation, access controls, human oversight and a documented support process.

## Author

**Upenyu Hlangabeza**
