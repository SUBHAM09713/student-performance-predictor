# 🎓 Student Performance Predictor

Predicts a secondary-school student's **final grade** and **pass/fail risk** from study habits, family background and lifestyle. The idea is to flag struggling students **early in the year**, before exam grades exist, so teachers can step in.

Built with Python, scikit-learn and Streamlit on the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez & Silva, 2008).

## What's interesting about this project

The dataset includes first- and second-term grades (`G1`, `G2`). With them, predicting the final grade is easy, but by then it's too late to help the student. So I trained **two versions**:

| Version | Features | When you can use it |
|---|---|---|
| **Early warning** | Background, habits, lifestyle (no grades) | Start of the year |
| **With term grades** | Everything + G1, G2 | Near the end of the year |

Comparing the two shows how much predictive power the non-grade factors really have.

## Results

_Run `python -m src.train` and `python -m src.train --use-grades`, then copy the numbers from `models/metrics_*.json` here._

| Task | Metric | Early warning | With G1/G2 |
|---|---|---|---|
| Final grade (regression) | MAE ↓ | – | – |
| Final grade (regression) | R² ↑ | – | – |
| Pass/fail (classification) | Accuracy ↑ | – | – |
| Pass/fail (classification) | F1 ↑ | – | – |

Every model is compared against a dummy baseline (predict the mean / majority class), using 5-fold cross-validation on the training set. The test set (20%) is used only once, at the end.

## Project structure

```
├── app.py                 # Streamlit web app
├── notebooks/01_eda.ipynb # exploratory data analysis
├── src/
│   ├── data.py            # download + load the dataset
│   ├── features.py        # feature lists and preprocessing pipeline
│   └── train.py           # model comparison, training, saving
├── tests/                 # pytest checks for the pipeline
├── data/                  # CSVs land here (not committed)
└── models/                # trained models + metrics (not committed)
```

## Run it yourself

```bash
git clone https://github.com/SUBHAM09713/student-performance-predictor.git
cd student-performance-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data            # download the dataset
python -m src.train           # early-warning models
python -m src.train --use-grades
streamlit run app.py          # open the app at http://localhost:8501
pytest                        # run tests
```

## How it works

1. **Preprocessing:** one-hot encode the 17 categorical columns (yes/no, school, parent jobs…) and standardise the numeric ones, inside a scikit-learn `Pipeline` so there's no data leakage.
2. **Models compared:** baseline, Linear/Logistic Regression and Random Forest.
3. **Selection:** the model with the best cross-validated score (MAE for grades, F1 for pass/fail) is retrained on the full training set and saved.
4. **App:** the Streamlit app loads the early-warning models and returns a grade estimate plus pass probability.

## Limitations

- Small dataset (395 students in Maths) from two schools in Portugal, so results may not generalise.
- Some final grades are 0 (students who dropped out), which inflates regression error.
- Predictions are a support tool, not a judgement about any student.

## Next steps

- [ ] Try gradient boosting (XGBoost / LightGBM) and hyperparameter tuning
- [ ] Explain predictions with SHAP values
- [ ] Deploy the app on Streamlit Community Cloud

## Author

**Subham**, B.Tech CSE (AI & ML), KL University, Vijayawada · [GitHub](https://github.com/SUBHAM09713)
