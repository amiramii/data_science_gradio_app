# Member 1: athletes and teams (Paris 2024)

## Run (Python 3.12)
    cd Member1
    python -m venv .venv
    .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python app/app.py               # open http://127.0.0.1:7860
The results are already saved, so no training is needed.

## W&B
Paste your key after `WANDB_API_KEY=` in `.env` (never commit it), then `python src/wandb_tracking.py`.
It logs every clustering setting, plus the data and report artifacts. It does not retrain.

## Retrain (optional)
Open the notebooks in order, 01 to 06 (VS Code or Jupyter), and Run All.

## How it works
- `src/common.py`: row-wise cleaning helpers.
- Notebooks: cleaning (01-03), EDA (04-05), clustering comparison (06).
- `app/app.py`: loads cleaned CSVs, saved results.

## Decisions and limits
- The discipline prediction model was removed on request. The project now has clustering only (no supervised model or GridSearchCV).
- Missing birth place/country are filled from nationality. This is an assumption; see `birth_filled`.
- 818 of 7,808 team member codes have no match in athletes.csv; team averages use matched members only.
- Athletes without a recorded height are left out of athlete clustering.
