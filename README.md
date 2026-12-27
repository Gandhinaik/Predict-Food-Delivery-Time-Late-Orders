# 🛵 Food Delivery Time and Late Order Prediction

Predicts how long a food order will take and whether it will be late, using Random Forest models and an interactive Streamlit app.

## Dataset
`food_orders_class.csv`: 2,830 orders with 15 columns, including city, cuisine, distance, preparation time, weather, traffic, rider rating and promised time. About 25% of orders are late.

## Data cleaning
- Removed 30 duplicate rows and 8 impossible delivery times, leaving 2,792 orders
- Standardised weather labels from 20 variations to 4
- Filled 83 missing rider ratings with the median (4.4)

## Key insights
| Traffic | Late rate |
|---|---|
| Low | 3.3% |
| Medium | 7.4% |
| High | 31.4% |
| Jam | 83.0% |

## Modelling
Traffic was mapped to 0 to 3 (Low to Jam), other categories were one-hot encoded, and the data was split 70/30.

### Delivery time (25 features)
| Model | MAE (min) | RMSE | R² |
|---|---|---|---|
| Baseline (average) | 12.77 | 17.65 | 0.000 |
| Linear Regression | 6.49 | 9.40 | 0.717 |
| Decision Tree (depth 8) | 5.46 | 8.79 | 0.752 |
| Random Forest (depth 8) | 4.35 | 6.32 | 0.872 |

### Final models (6 features)
Both use `traffic_score`, `distance_km`, `prep_time_min`, `promised_time_min`, `weather_Rain` and `weather_Storm`.

| Task | Result on 838 test orders |
|---|---|
| Delivery time | MAE 4.11 min, R² 0.882 |
| Late prediction | Accuracy 89%, precision 78%, recall 78% |

## Run the app
```bash
pip install -r requirements.txt
streamlit run mpp.py
```
Keep `mpp.py`, `regression_model.joblib` and `classification_model.joblib` in the same folder.

## Limitations
- Predictions are less reliable outside the training ranges (traffic 0 to 3, distance 0.4 to 14 km, preparation 4 to 36 min, promised 25 to 80 min).
- The two models are separate, so their answers can occasionally disagree.
- Features and tree depths were compared using the test set, so the scores may be slightly optimistic.

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib, Streamlit
