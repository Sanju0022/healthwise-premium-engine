> MAIB Machine Learning lab. All data is synthetic coursework data; this is a teaching exercise, not an insurance product. The instructor's lab handout and answer key are not included.

---

# HealthWise Smart Premium Engine

Two-stage pricing: a decision tree sorts each customer into a risk tier (Low / Medium / High),
then that tier's own linear regression predicts the annual charge. The premium equals that expected
charge by default; loadings, a safety cushion and a wellness credit are optional business settings.

## What's new in v2 (bias audit, linked sliders, themes)
- **Bias & fairness audit** (notebook Extension 3, app tab "⚖️ Bias & fairness", dashboard section "Is it fair?").
  Workouts were removed from Stage 2 because they duplicate BMI (r = −0.78) and got a wrong-sign weight;
  region was removed because its weights are noise (p > 0.2); Stage 1 never used sex or region.
  Cost in accuracy: cross-validated MAE $1,661 → $1,665.
- **Gender-neutral pricing by default**, with a toggle to see the gender-aware model.
- **Premium check:** cross-validated premiums = 99.9% of actual costs. Loadings are now 0% by default.
- **Linked sliders:** BMI follows the typical BMI for the age (and for the workouts, if you set them);
  workouts follow the typical level for the BMI. Once you move a slider it is "📌 set by you" and stays
  fixed; "↺ auto" / "back to auto" hands it back. Presets fix both.
- **Workouts and price:** workouts affect the price through BMI (leave BMI on auto and change workouts).
  The optional wellness credit rewards workouts above 3/week as a business policy.
- **Light and dark themes:** the Streamlit app follows your system setting; switch anytime with
  ⋮ menu → Settings → Theme. The HTML dashboard has an Auto / Light / Dark switch at the top right.

## Files
| File | What it is |
|---|---|
| `HealthWise_Lab.ipynb` | The full lab (Parts A–E + extensions + bonus), executed, with reflections |
| `app.py` | Streamlit GUI + dashboard (9 tabs: quote, what-if, portfolio, Stage 1, Stage 2, bias & fairness, segments & PCA, formula, batch scoring) |
| `healthwise_model.joblib` | Saved engine v2 (Task E1). Re-created every time you run the notebook |
| `healthwise.csv` | The dataset (the app needs it next to `app.py`) |
| `unseen_customers_sample.csv` | Six made-up customers for Task E3 — replace with your instructor's `test_customers.csv` |
| `unseen_customers_scored.csv` | The notebook's scored output for E3 |
| `healthwise_dashboard.html` | Stand-alone web version of the calculator + dashboard (opens in any browser) |
| `.streamlit/config.toml` | Light and dark colour palettes for the app |

## Run
```
pip install -r requirements.txt
jupyter notebook HealthWise_Lab.ipynb      # Kernel → Restart & Run All
streamlit run app.py
```
Colab: upload `healthwise.csv` (and `test_customers.csv` if you have it) and run all cells. The ipywidgets GUI in Task E2 (with linked sliders) works in Colab.

If `healthwise_model.joblib` is missing, from the older v1 engine, or saved with a different scikit-learn version, the app retrains the same models from `healthwise.csv` automatically.
