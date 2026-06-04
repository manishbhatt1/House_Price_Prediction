# House Price Prediction

A regression project that predicts median house prices in California districts using XGBoost, trained on the California Housing dataset.

---

## The Problem

Real estate pricing is influenced by dozens of overlapping factors — location, income levels, housing density, proximity to the ocean. This project explores how well a gradient boosting model can learn those patterns and produce accurate price estimates from structured tabular data.

---

## Dataset

**California Housing Dataset** (via Scikit-learn / StatLib)

- 20,640 district-level records
- Features: median income, house age, average rooms, average bedrooms, population, average occupancy, latitude, longitude, ocean proximity
- Target: Median house value (in $100,000s)

---

## What I did

- Explored correlations between features and target using a heatmap — median income showed the strongest positive correlation with price
- Handled missing values in the `total_bedrooms` column
- Applied log transformation on skewed features to improve model performance
- Trained an XGBoost Regressor and tuned key hyperparameters
- Evaluated using Mean Squared Error (MSE) and R² score

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | Correlation heatmaps & distribution plots |
| XGBoost | Gradient boosting regression |
| Scikit-learn | Preprocessing & evaluation metrics |
| Jupyter Notebook | Development environment |

---

## Results

| Metric | Score |
|---|---|
| Model | XGBoost Regressor |
| R² Score | ~0.83 |
| Mean Squared Error | ~0.22 |

An R² of 0.83 means the model explains around 83% of the variance in house prices — solid performance for a single-model baseline without ensembling.

---

## How to run

```bash
git clone https://github.com/manishbhatt1/House_Price_Prediction.git
cd House_Price_Prediction
pip install pandas numpy matplotlib seaborn xgboost scikit-learn
jupyter notebook House_Price_Prediction.ipynb
```

---

## Key takeaways

Median income is by far the strongest predictor of house price — more than location features alone. XGBoost handled the non-linear relationships well without much manual feature engineering, which speaks to why it dominates structured data competitions.
