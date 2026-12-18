# Hotel Booking Cancellation Prediction

## Overview

Binary classification of hotel booking cancellations using booking history and guest reviews. The project compares machine learning models using both classification metrics and a simulated business revenue objective.

## Data

The data was provided for educational purposes: 35,341 booking records and 25,177 guest reviews. The original datasets and database credentials are not distributed.

## Methodology

- Exploratory data analysis, data cleaning and feature engineering.
- Historical review matching, text preprocessing and TF-IDF vectorization.
- Chronological train/calibration/test split (60/20/20) and time-series cross-validation.
- Random Forest and CatBoost comparison, with Optuna hyperparameter optimization based on Incremental Revenue (IR).
- Isotonic probability calibration and business-oriented threshold selection.
- Model interpretation using SHAP.

## Results

The final model is a calibrated Random Forest classifier, with a threshold of 0.483 selected on the calibration set.

| Metric | Held-out test set |
| --- | ---: |
| Accuracy | 0.86 |
| Precision (cancellation) | 0.77 |
| Recall (cancellation) | 0.57 |
| F1-score (cancellation) | 0.65 |
| Estimated incremental revenue | RUB 75,028,000 |
| Relative incremental revenue | +33.05% |
| Relative reduction in cancellations | 56.64% |
| Remaining cancellation rate | 10.00% |
| Relative occupancy change | -5.11% |

The estimated occupancy change and remaining cancellation rate meet the modeled targets on the test set. The relative revenue uplift falls short of the 50% target. These figures are retrospective estimates under the notebook's business assumptions, not realized revenue or evidence of production deployment.

## Repository contents and usage

- `hotel_booking_cancellation.ipynb` — original analysis in Russian, with saved aggregate results and plots; reviewed for public sharing.
- `requirements.txt` — Python dependencies inferred from notebook imports.
- `.env.example` — example database configuration.

The notebook can be viewed directly on GitHub or opened locally with Jupyter. To rerun it, install dependencies with `pip install -r requirements.txt` and set `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT` and `DB_NAME` in the environment before launching Jupyter. The `.env.example` file is a reference only. An authorized PostgreSQL database with the expected `hotel_bookings` and `hotel_reviews` tables is required. The original data is not publicly available in this repository, so full reproduction is not possible with the repository alone.
