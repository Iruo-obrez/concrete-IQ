# CONCRETE IQ: Concrete Strength Predictor

A machine learning web app that predicts the **compressive strength of concrete (MPa)**
from its mix design and curing age. A **Random Forest Regressor** trained on the
UCI Concrete Compressive Strength dataset powers it, and the interface is built
with Streamlit in a black-and-white engineering-dashboard style.

> This is a machine learning estimate, not a certified laboratory test.

## How to run

You need **Python 3.11 or newer**. Check with `python3 --version` (on Windows: `python --version`).
If it's missing or older, install it from https://www.python.org/downloads/.

### First time only: set up

Open **Terminal** and run these commands one at a time:

```bash
cd ~/PythonProjects/concrete-strength-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
```

These commands:

1. Go to the project folder (if you unzipped it somewhere else, `cd` there instead).
2. Create a private Python environment in `.venv` so the libraries don't affect anything else.
3. Switch the terminal into that environment. Your prompt now starts with `(.venv)`.
4. Install the libraries listed in `requirements.txt`.
5. Train the model (under a minute) and print its real R², MAE and RMSE. A trained model is
   already included, but retraining makes it match your installed version of scikit-learn.

**Windows (PowerShell):** use `cd` with your folder path, then `python -m venv .venv`,
`.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt` and `python train_model.py`.

### Every time: start the app

```bash
cd ~/PythonProjects/concrete-strength-predictor
source .venv/bin/activate
streamlit run app.py
```

Your browser opens the app at **http://localhost:8501**. Keep the Terminal window open
while you use it; press `Ctrl + C` there to stop the app.

> Always start it from inside the project folder, or Streamlit won't find the
> black-and-white theme in `.streamlit/config.toml`.

### Open it on your phone

A phone can't run the Python code itself, but it can open the app running on your computer:

1. Connect the phone to the **same Wi-Fi** as the computer.
2. Start the app on the computer as above. Terminal prints a **Network URL**,
   such as `http://192.168.0.10:8501`.
3. Type that address into the phone's browser. The layout adapts to the small screen;
   tap the `>>` button at the top left for the menu.

If the phone can't connect, allow incoming connections for Python when macOS asks,
and check that both devices are on the same network.

---

## Features

- **Dashboard:** total predictions, the model's real R² score, average predicted strength and recent activity.
- **Strength Predictor:** eight labelled inputs in four sections (cementitious materials, water & admixtures, aggregates, curing age), with:
  - input validation (missing, negative or unrealistic values are rejected);
  - warnings when a value is outside the range the model was trained on;
  - the predicted strength, a visual strength meter and a plain-English interpretation;
  - how much the 200 trees agree, the mix composition (including water–cement ratio) and a strength-over-curing-age chart;
  - **Load sample mix**, which fills the form with a real test-set mix so you can compare the prediction with its laboratory result.
- **Prediction History:** every prediction is saved in SQLite, with its date, time and inputs. You can delete one record, delete all of them, or export to CSV.
- **Model Performance:** R², MAE, RMSE and 5-fold cross-validation, an actual-vs-predicted chart, feature importance, a Linear Regression baseline and an overfitting check.
- **About Project:** the problem, the pipeline, the dataset and the limitations.
- Responsive layout for desktop and mobile.

## Model results (test set of 201 unseen mixes)

| Metric | Random Forest | Linear Regression (baseline) |
|---|---|---|
| R² | **0.912** | 0.580 |
| MAE | **3.48 MPa** | 8.90 MPa |
| RMSE | **5.11 MPa** | 11.19 MPa |

5-fold cross-validation R² on the training data: **0.888 ± 0.008**.
`train_model.py` produces every number above, and the app reads them from `model/metrics.json`.

---

## Project structure

```
concrete-strength-predictor/
├── app.py                  # Streamlit web app (all pages and UI)
├── train_model.py          # loads data, trains + evaluates the model, saves it
├── database.py             # SQLite functions for prediction history
├── style.css               # black-and-white styling used by app.py
├── requirements.txt        # Python libraries to install
├── README.md               # this file
├── PROJECT_EXPLANATION.md  # full explanation + defence Q&A + presentation script
├── .streamlit/
│   └── config.toml         # Streamlit theme (colours, font, sidebar)
├── data/
│   ├── concrete_data.csv   # UCI dataset (1,030 rows)
│   ├── README.md           # dataset source and licence
│   └── predictions.db      # created automatically: your prediction history
└── model/
    ├── concrete_model.joblib  # the trained Random Forest (created by train_model.py)
    └── metrics.json           # evaluation results (created by train_model.py)
```

---

## Using the app

1. Open **Strength Predictor** from the sidebar (or the button on the dashboard).
2. Enter all eight values (use `0` for ingredients the mix does not contain), or press **Load sample mix**.
3. Press **Predict Strength** (or press Enter).
4. Review the result, then see it saved under **Prediction History**.

To start with an empty history, delete `data/predictions.db` or use **Clear all** on the History page.

## Troubleshooting

| Problem | Fix |
|---|---|
| App says "The model is not ready yet" | Run `python train_model.py` and refresh the page. |
| `Dataset not found` when training | See `data/README.md` to download the UCI dataset. |
| Sidebar mentions a scikit-learn version mismatch | Run `python train_model.py` to retrain with your version. |
| `streamlit: command not found` | Activate the virtual environment first (see How to run). |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |

## Dataset and licence

UCI Machine Learning Repository: [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength),
donated by Prof. I-Cheng Yeh, licensed CC BY 4.0. Reference: I-C. Yeh (1998),
*Cement and Concrete Research*, 28(12), 1797–1808.

## Disclaimer

Concrete IQ gives statistical estimates based on historical laboratory data. It does
not certify strength or structural suitability. Always confirm strength with standard
laboratory testing and qualified engineering judgement.
