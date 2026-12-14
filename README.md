# QML-X: Hybrid Quantum Machine Learning Platform

Educational platform comparing classical classifiers with a Qiskit statevector fidelity-kernel SVM and an optional Variational Quantum Classifier (VQC).

**No quantum advantage is assumed or claimed.** Small statevector simulations are often slower than classical models. This project studies quantum feature maps and hybrid classification on small datasets.

## Requirements
- Python 3.10–3.12 recommended
- 8 GB RAM minimum; 16 GB preferred
- No physical quantum computer or GPU required

## Install on Windows PowerShell
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
If `py -3.11` is unavailable, use `python -m venv .venv` with a supported Python version.

## First run
1. Open this folder in VS Code.
2. Activate the virtual environment.
3. Install requirements.
4. Run `streamlit run app.py`.
5. Select Iris (binary), then start with 40–60 total samples.
6. Compare Logistic Regression, RBF SVM, and Quantum Kernel SVM.
7. Try VQC only after the quantum-kernel model works.

## CSV format
Upload a CSV with numeric feature columns and one target column. Select the target column in the sidebar. Missing target rows are removed; non-numeric feature columns are ignored.

## Run tests
```powershell
pytest -q
```

## Suggested AKTU title
**QML-X: A Hybrid Quantum Machine Learning Platform for Comparative Classification**

Record your own experimental results and screenshots. Do not invent accuracy figures. Cite Qiskit, Scikit-learn, and the datasets in your report.
