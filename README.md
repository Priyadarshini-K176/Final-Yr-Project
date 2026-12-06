# Importance-Guided Privacy Allocation for Android Malware Detection Using Local Differential Privacy

A full-stack, reproducible final-year engineering project combining **Local Differential Privacy (LDP)**, **Machine Learning (XGBoost, Random Forest, ANN)**, **Static APK Analysis (Androguard)**, **FastAPI**, and **React + Recharts**.

## Project Structure
- `dataset/` — Drebin-215 CSV dataset (`drebin-215-dataset-5560malware-9476-benign.csv`).
- `privacy/` — Binary Randomized Response and constrained budget allocation (`uniform`, `importance`, `inverse`) with exact sequential composition.
- `ml_pipeline/` — Leakage-free data cleaning, deduplication, stratified splitting, and validation-set permutation feature importance.
- `experiments/` — Reproducible evaluation across $\epsilon \in \{1, 2, 4, 8, 16\}$, 3 allocation strategies, 3 classifiers (`XGBoost`, `RandomForest`, `ANN`), and 3 random seeds.
- `feature_extraction/` — Safe static APK analysis using Androguard (never executes APKs).
- `backend/` — FastAPI server + SQLite scan history (stores metadata only, never raw feature vectors).
- `frontend/` — React + Recharts cybersecurity dashboard (6 pages).
- `tests/` — Unit and integration tests (`pytest`).
- `documentation/` — 16-section final-year project report outline and presentation outline.

---

## Setup & Run (For Anyone Cloning This Repository)

### Prerequisites
- **Python 3.11+**
- **Node.js 18+ & npm**

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Set Up Python Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. (Optional) Re-run Experiments & Train Models
Pre-trained models (`models/`) and experimental results (`results/experiment_results.json`) are already included. To reproduce them from scratch:
```bash
python experiments/run_experiments.py
```

### 4. Start the Backend (Terminal 1)
```bash
uvicorn backend.app:app --reload --port 8000
```
API docs: `http://127.0.0.1:8000/docs`

### 5. Start the Frontend (Terminal 2)
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser.

### 6. Run Tests
```bash
pytest -v tests/test_all.py
```
