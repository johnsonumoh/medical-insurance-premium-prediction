
# Medical Insurance Premium Prediction

Predicting yearly health insurance premiums (in Indian rupees, ₹) from a person's age, body measurements and medical history.

**Tools:** Python, pandas, scikit-learn, Plotly

## The question

Insurers price risk. Which personal and health details drive a premium, and how well can a model predict it?

## Data

- Source: Kaggle, *Medical Insurance Premium Prediction* (author: tejashvi14)
- 986 people, 11 columns, no missing values, no duplicate rows
- Target: `PremiumPrice` (₹15,000 to ₹40,000, average about ₹24,337)
- Features: age, height, weight, diabetes, blood pressure problems, transplants, chronic diseases, known allergies, family history of cancer, number of major surgeries

## What I found

- **Age is the main driver.** It has the strongest link to price (correlation 0.70) and about 62% of the random forest's feature importance.
- **Prices come in bands, not a smooth line.** The histogram has several peaks (about ₹15k, 23k, 28-30k, 35k, 40k). Under age 30, almost everyone is in the lowest band. Price steps up with age.
- **Transplants and major surgeries raise price** (correlations 0.29 and 0.26). Known allergies and diabetes barely matter.
- **BMI did not help much in a straight-line test.** I built BMI from height and weight. It linked to price less (0.10) than weight alone (0.14). I kept it to show the test. The random forest still used it a little.

## Method

1. Checked shape, types, missing values and duplicates.
2. Explored the data with Plotly: price histogram, age vs premium, price by transplant.
3. Built a **lazy baseline**: predict the average price for everyone.
4. Split the data 80/20 (`random_state=42`: 788 train, 198 test).
5. Trained linear regression and a random forest.
6. Used **5-fold cross-validation** to check that the score is stable across the data and not just a lucky score on one split (my test set is only 198 rows).
7. Reduced overfitting by tuning one setting (`min_samples_leaf`), trying only 3 values.

## Results

Typical error is measured with MAE (mean absolute error, in ₹). R² is the share of price differences the model explains.

| Model | Test MAE | Test R² | 5-fold mean R² |
|---|---|---|---|
| Baseline (average price) | 5,308 | 0 | n/a |
| Linear regression | 2,586 | 0.71 | 0.63 |
| Random forest (default) | 1,010 | 0.89 | 0.79 |
| **Random forest (`min_samples_leaf=5`, final)** | **1,170** | **0.89** | **0.79** |

| `min_samples_leaf` | 5-fold mean R² |
|---|---|
| 1 (default) | 0.787 |
| 5 (chosen) | 0.794 |
| 10 | 0.779 |

**Final model:** a typical prediction is off by about **₹1,170**, against **₹5,308** for the baseline (about 78% less error).

## Honest notes

- **The 0.89 test score was a lucky split.** Across 5 folds the forest averaged **0.79** (range 0.69 to 0.90). The fair number to quote is 0.79.
- **The random forest beat linear regression in every fold** (0.79 vs 0.63 average).
- **Overfitting:** the default forest scored 0.97 on training data. Setting `min_samples_leaf=5` cut that to 0.85 with the same accuracy, so I trust it more. I chose it using cross-validation, not the test set. It has a slightly higher test error (1,170 vs 1,010), and I accepted that.
- **Prediction pattern:** the model guesses low prices a bit too high and high prices a bit too low, because a forest averages many trees.

## Limits

- Small dataset (986 people), from one source.
- Prices are in bands, so a few people are badly mispredicted (for example, young people paying a high band).
- This is a learning project. It is not a real pricing tool.

## Charts

<img width="820" height="293" alt="image" src="https://github.com/user-attachments/assets/198a7d27-043d-4c58-85a6-0148ffc41808" />
<img width="833" height="534" alt="image" src="https://github.com/user-attachments/assets/644c7ba9-1f05-4711-9da7-0e0fc667402c" />
<img width="853" height="282" alt="image" src="https://github.com/user-attachments/assets/743c1bca-89f1-4472-9d54-dc16511004fe" />
<img width="827" height="294" alt="image" src="https://github.com/user-attachments/assets/ca397231-d128-40bb-9bc8-91336f80940c" />



## Files

- `Medical_insurance_premium.ipynb`: the full analysis, runs top to bottom
- `Medicalpremium.csv`: the data (https://www.kaggle.com/tejashvi14/medical-insurance-premium-prediction)

## What I learned

- Always build a baseline first. It tells you what "good" means.
- One test split can flatter a model. Check with cross-validation.
- A feature that does not help is still worth testing and reporting.
