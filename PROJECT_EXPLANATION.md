# Concrete IQ: Project Explanation

**Concrete Strength Predictor Using Machine Learning**

The figures in this document come from running `train_model.py` on the UCI dataset
(random seed 42). If you retrain with a different seed or dataset, update them from
the console output or the **Model Performance** page.

---

## 1. Introduction

Concrete is the most widely used construction material in the world, and its most
important property is **compressive strength**: how much crushing load it can carry,
measured in megapascals (MPa). Engineers specify a target strength for every structure,
and the mix of ingredients has to be designed to reach it.

Concrete IQ is a web application that **estimates the compressive strength of a concrete
mix** from the quantities of its seven ingredients and its curing age. It uses a
machine learning model trained on 1,005 real laboratory test results. The user enters a
mix, the model predicts the strength instantly, and the app explains the result, stores it
in a history, and shows how accurate the model is.

## 2. Problem Statement

Today, concrete strength is measured by casting cubes or cylinders, curing them for
days or weeks (commonly 7 and 28 days), and crushing them in a laboratory. This is
reliable, but it is **slow and costly** when you only want to compare candidate mix
designs.

Strength is also hard to calculate by hand. It depends on several ingredients at once
(cement, water, slag, fly ash, admixtures and aggregates), and on curing age, in a
**non-linear** way. For example, the effect of adding cement depends on how much water
is present and how long the concrete has cured. Simple formulas cannot capture all of
these interactions.

**The problem:** how can we quickly and reasonably estimate the compressive strength of a
concrete mix before laboratory testing, using existing historical test data?

## 3. Aim and Objectives

**Aim:** to develop a machine learning application that predicts concrete compressive
strength from mix composition and curing age.

**Objectives:**

1. Obtain and clean a reliable public dataset of concrete mixes and measured strengths.
2. Train a regression model (Random Forest) on 80% of the data.
3. Evaluate it honestly on the remaining 20% using R², MAE and RMSE.
4. Save the trained model so the application does not retrain on every start.
5. Build an easy-to-use web interface with input validation and clear results.
6. Store prediction history in a local database, with the option to delete records.
7. Clearly communicate the model's accuracy and limitations to the user.

## 4. How the Application Works

There are two separate stages.

**Stage 1: Training (run once with `python train_model.py`)**

1. Load the dataset (`data/concrete_data.csv`).
2. Clean it: check the columns, remove invalid rows, and remove 25 duplicate rows.
3. Split the data into 804 training mixes (80%) and 201 test mixes (20%).
4. Train a Random Forest of 200 decision trees on the training mixes.
5. Test it on the 201 unseen mixes and calculate R², MAE and RMSE.
6. Save the model (`model/concrete_model.joblib`) and the results (`model/metrics.json`).

**Stage 2: Using the app (`streamlit run app.py`)**

1. The app loads the saved model and results once and keeps them in memory.
2. The user enters the eight values on the **Strength Predictor** page.
3. The inputs are validated: nothing missing, nothing negative, nothing unrealistic.
   If a value is outside the range seen in training, the app warns the user.
4. The model predicts the strength. The app shows the value, a strength meter, how much
   the trees agreed, an interpretation, the mix composition and a strength-over-age chart.
5. The prediction is saved to the SQLite database and appears in **Prediction History**.

## 5. Why Machine Learning Is Used

- The relationship between ingredients, age and strength is **complex and non-linear**.
  Writing it as a fixed formula is very difficult.
- We have **historical laboratory data**: real mixes with their measured strengths.
  Machine learning can learn the relationship directly from these examples instead of
  us guessing the formula.
- Once trained, the model gives an **instant estimate** for a new mix. This is useful for
  comparing mix designs before committing to physical tests.
- We can **measure** how good it is on data it has never seen, so its accuracy is evidence
  rather than an assumption.

**Why regression?** The output, strength in MPa, is a **continuous number** (for example
37.4 MPa), not a category. Predicting a continuous number is a **regression** problem.
Classification would only put a mix into a group such as "low" or "high", which would
throw away the precise value engineers care about.

## 6. Why Random Forest Regression Was Selected

A **decision tree** predicts by asking a series of yes/no questions, for example
"Is age above 21 days?" and then "Is cement above 350 kg/m³?", until it reaches a leaf
that holds a strength value. One tree on its own tends to memorise its training data.

A **Random Forest** builds many trees (200 here). Each tree is trained on a different
random sample of the training rows, drawn *with replacement* (called **bootstrapping**),
so every tree learns slightly different rules.

> Precise detail: Random Forests can also randomise which inputs each split may use
> (the `max_features` setting). For regression, scikit-learn's default considers all
> eight inputs at every split, and this project keeps that default, so here the
> randomness comes from bootstrapping.

The final prediction is the **average of all 200 trees**. Averaging many slightly
different trees cancels out their individual mistakes, which makes the forest far more
accurate and stable than a single tree.

Reasons it suits this project:

| Reason | Why it matters here |
|---|---|
| Handles non-linear relationships and interactions | Strength rises quickly in the first weeks, then levels off; the effect of cement depends on water and age. |
| Needs no feature scaling | Inputs have very different ranges (age 1–365 days, coarse aggregate 801–1,145 kg/m³). Trees compare thresholds, so scale does not matter. |
| Works well on small tabular datasets | About 1,000 rows is ideal for Random Forest; deep learning usually needs much more data. |
| Few settings to tune | Good results with sensible defaults, which makes it simple to explain and reproduce. |
| Provides feature importance | We can show which inputs the model relied on most. |
| Proven by comparison | On the same split, Random Forest scored R² 0.912 vs 0.580 for Linear Regression. |

## 7. The Dataset and Its Eight Input Features

**Source:** UCI Machine Learning Repository, *Concrete Compressive Strength* dataset,
donated by Prof. I-Cheng Yeh (Yeh, 1998, *Cement and Concrete Research*), licensed CC BY 4.0.
It contains **1,030 laboratory-tested mixes**, with no missing values. **25 exact duplicate
rows** were removed, leaving **1,005 mixes**. All ingredient quantities are in kilograms
per cubic metre of concrete.

| # | Feature | Unit | Range in data | What it is |
|---|---|---|---|---|
| 1 | Cement | kg/m³ | 102 – 540 | The main binder. Reacts with water (hydration) to harden. More cement usually means more strength. |
| 2 | Blast Furnace Slag | kg/m³ | 0 – 359.4 | A by-product of steel making used as a partial cement replacement. Gains strength more slowly. |
| 3 | Fly Ash | kg/m³ | 0 – 200.1 | A by-product of coal power stations, also a partial cement replacement. Improves workability; slower strength gain. |
| 4 | Water | kg/m³ | 121.75 – 247 | Needed for hydration, but too much water weakens concrete (the water–cement ratio rule). |
| 5 | Superplasticizer | kg/m³ | 0 – 32.2 | A chemical admixture that keeps the mix workable with less water, which allows higher strength. |
| 6 | Coarse Aggregate | kg/m³ | 801 – 1,145 | Gravel or crushed stone; forms the skeleton of the concrete. |
| 7 | Fine Aggregate | kg/m³ | 594 – 992.6 | Sand; fills the gaps between coarse aggregate. |
| 8 | Age | days | 1 – 365 | Curing time since casting. Strength increases with age, quickly at first. |

**Target (output):** compressive strength in MPa, ranging from **2.33 to 82.6 MPa** (mean
35.25 MPa) in the cleaned data.

Note that most tests were done at standard ages: 425 of the 1,030 original rows are
28-day results, and only about 6% are older than 100 days.

## 8. Training and Testing

The data is split randomly into:

- **Training set: 80% (804 mixes).** The model learns from these.
- **Test set: 20% (201 mixes).** These are hidden during training and used only to
  evaluate the model.

This mimics real use: the model is judged on **mixes it has never seen**, just like a
new mix a user types in. Testing on the training data would be like marking a student's
exam using the exact questions they practised. The score would look better than the
student really is.

`random_state=42` fixes the random shuffling, so anyone who runs the script gets the
**same split and the same results** (reproducibility).

Extra checks performed:

- **Overfitting check:** training R² is 0.985 and test R² is 0.912. A Random Forest
  always fits its training data closely; the test score is the honest one, and it is
  still high, so the model generalises well.
- **5-fold cross-validation:** the training set is split into 5 parts. The model is trained
  5 times, each time tested on a different part. The mean R² is **0.888 ± 0.008**. The small
  spread shows the result does not depend on one lucky split.
- **Baseline comparison:** a Linear Regression trained on the same split scored only
  **R² 0.580**, which shows the relationship is non-linear and justifies using a Random Forest.

## 9. Evaluation Metrics: R², MAE and RMSE

All three compare the model's predictions on the 201 test mixes with the real laboratory
values.

**R² (coefficient of determination): 0.912**
- It measures how much of the variation in strength the model explains.
- 1.0 is perfect; 0 means no better than always guessing the average strength.
- 0.912 means the model explains about **91% of the variation** in strength between mixes.

**MAE (mean absolute error): 3.48 MPa**
- The average size of the error, ignoring whether it is too high or too low.
- On average, a prediction is about **3.5 MPa away** from the laboratory result.
- It is easy to understand because it is in the same unit as strength.

**RMSE (root mean squared error): 5.11 MPa**
- Errors are squared before averaging (then square-rooted), so **large errors count more**.
- RMSE is always at least as large as MAE. Here 5.11 > 3.48, which tells us most errors are
  small but a few predictions are off by more. You can see them as the dots furthest from
  the diagonal line on the Model Performance chart.

Lower MAE and RMSE are better; higher R² is better.

## 10. System Architecture

```
            ┌───────────────────────── TRAINING (run once) ─────────────────────────┐
            │                                                                       │
            │  data/concrete_data.csv ──► train_model.py ──► model/concrete_model.joblib
            │     (UCI dataset)            load · clean ·     model/metrics.json      │
            │                              split · train ·                          │
            │                              evaluate                                 │
            └───────────────────────────────────────────────────────────────────────┘
                                                │ (saved files)
                                                ▼
            ┌───────────────────────── APPLICATION (every launch) ──────────────────┐
            │                                                                       │
            │   Web browser  ◄──────►  app.py (Streamlit)                           │
            │   (user)                  · loads model + metrics (cached)            │
            │                           · validates inputs                          │
            │                           · predicts + interprets                     │
            │                           · draws pages and Plotly charts             │
            │                                  │                                    │
            │                                  ▼                                    │
            │                           database.py ──► data/predictions.db (SQLite)│
            └───────────────────────────────────────────────────────────────────────┘
```

| File | Responsibility |
|---|---|
| `train_model.py` | Loads and cleans data, splits 80/20, trains the Random Forest, evaluates it, saves the model and metrics. Also defines shared settings (feature names, file paths). |
| `app.py` | The Streamlit web app: sidebar navigation, five pages, validation, prediction, interpretation and charts. |
| `database.py` | Small SQLite functions: create table, save, list, delete one, delete all. |
| `style.css` | The black-and-white visual design. |
| `.streamlit/config.toml` | Theme colours and font. |

**Technology stack:** Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit, Plotly, SQLite.

## 11. Limitations

1. **Limited by the dataset.** The model only knows the 1,005 mixes it learned from. Mixes
   unlike those (e.g. cement above 540 kg/m³ or ultra-high-performance concrete) are less
   reliable. The app warns when an input is outside the training range.
2. **Random Forests do not extrapolate.** A forest cannot predict above the highest or below
   the lowest strength it has seen (about 2–83 MPa).
3. **Missing factors.** The data does not record cement type, aggregate shape or strength,
   curing temperature and humidity, or how the concrete was mixed and compacted. All of
   these affect real strength.
4. **Sparse data at long ages.** Only about 6% of tests are older than 100 days, so long-term
   predictions are less certain. Most data is at 3, 7 and 28 days, which is why the
   strength-over-age chart can show steps between those ages.
5. **Average error of about 3.5 MPa.** This is fine for comparing mixes, but not precise enough
   to certify a structure.
6. **Not a laboratory test.** The results are estimates and must not be used to approve
   structural designs.

## 12. Possible Future Improvements

1. **Hyperparameter tuning** (e.g. GridSearchCV on number of trees and tree depth).
2. **Try gradient boosting models** such as XGBoost or LightGBM, which often score higher on
   this dataset.
3. **Engineered features**, such as the water–cement and water–binder ratios as model inputs.
4. **Proper prediction intervals** (e.g. quantile regression forests) instead of only the
   tree-spread range.
5. **More and newer data**, including local materials, cement type and curing conditions.
6. **Explainability per prediction** (e.g. SHAP values), showing why a mix got its estimate.
7. **Mix optimisation:** suggest the cheapest mix that reaches a target strength.
8. **User accounts and cloud deployment** so several engineers can share history.

---

## Likely Project Defence Questions and Answers

**1. Why is this a regression problem and not classification?**
Because the output, compressive strength in MPa, is a continuous number such as 37.4.
Regression predicts numbers; classification predicts categories. Turning strength into
categories like "low/medium/high" would lose the exact value engineers need.

**2. Why did you choose Random Forest instead of Linear Regression or a neural network?**
The relationship between ingredients, age and strength is non-linear, and I proved that
on the same test set: Linear Regression scored R² 0.580, while Random Forest scored 0.912.
A neural network could also work, but with only about 1,000 rows it needs more tuning, is
harder to explain, and is not clearly better. Random Forest is accurate, needs no scaling,
has few settings and gives feature importance.

**3. How does a Random Forest actually make a prediction?**
It contains 200 decision trees. Each tree was trained on a random sample of the training
data and asks a series of yes/no questions about the inputs, such as "is age over 21 days?",
until it reaches an answer. For a new mix, all 200 trees give their own estimate and the
forest returns the average. Averaging reduces the mistakes of individual trees.

**4. What does your R² of 0.912 mean?**
The model explains about 91% of the variation in concrete strength across the 201 test
mixes it had never seen. 1.0 would be perfect; 0 would be no better than always guessing
the average strength.

**5. What are MAE and RMSE, and why is your RMSE larger than your MAE?**
MAE is the average size of the errors: on average my predictions are 3.48 MPa away from
the lab result. RMSE squares the errors before averaging, so big errors count more: 5.11 MPa.
RMSE being larger means most errors are small, but a few predictions miss by more.

**6. Why did you split the data 80/20, and what does `random_state=42` do?**
80/20 is a standard split. It keeps most of the data for learning while leaving 201 mixes,
enough for a fair test. The test set is never used in training, so the score reflects
performance on new mixes. `random_state=42` fixes the random shuffle so the results are
reproducible. The number 42 itself is arbitrary.

**7. How do you know your model is not overfitting?**
Three checks. First, I test on unseen data: test R² is 0.912. Second, I compare it with the
training R² of 0.985. A Random Forest always fits training data closely, but the test score
stays high, so it generalises. Third, 5-fold cross-validation gave 0.888 ± 0.008, so the
result is consistent across different splits, not a lucky one.

**8. Why did you remove duplicate rows?**
The original file has 25 exact duplicate rows. If one copy landed in the training set and the
other in the test set, the model would effectively be tested on data it had already seen,
making the score look better than it really is. Removing them keeps the evaluation honest.

**9. Did you normalise or scale the features? Why not?**
No, because Random Forests don't need it. A tree splits on thresholds like "cement > 350",
and that question works the same whatever the scale of the number. Scaling matters for
methods based on distances or gradients, like k-nearest neighbours or neural networks.

**10. Which inputs matter most, and does that make engineering sense?**
According to the model's feature importance, age (35.8%) and cement (30.7%) matter most,
followed by water (8.9%) and superplasticizer (8.4%). This matches concrete engineering:
strength grows with curing time and cement content, while water reduces strength and
superplasticizer lets you use less water.

**11. What happens if a user enters missing or unrealistic values?**
The app validates every input before predicting. Missing values, negative numbers, zero
for essential ingredients like cement or water, and physically unrealistic values are
rejected with a clear message. If a value is valid but outside the range seen in training,
the app still predicts but warns that the estimate is less reliable.

**12. What does "80% of the trees predicted between X and Y" mean? Is it a confidence interval?**
It is not a formal statistical confidence interval. I take the 200 individual tree
predictions and report the 10th and 90th percentiles. It shows how much the trees agree.
A narrow range means they agree; a wide range means the mix is harder to predict. Proper
prediction intervals are listed as a future improvement.

**13. Why does the strength-over-age chart sometimes have steps or flat parts?**
Each point is a separate prediction for the same mix at a different age. A Random Forest
gives step-shaped predictions because trees split on thresholds. Also, most of the data is at
standard ages (3, 7, 28 days), and only about 6% is older than 100 days, so the model has
little information between and beyond those ages. That's a limitation of the data, and I
show it honestly instead of smoothing it away.

**14. Why save the model with Joblib, and how is prediction history stored?**
Training takes time, so `train_model.py` trains once and saves the model with Joblib,
which stores large scikit-learn objects efficiently. The app loads that file at startup
and caches it in memory. Prediction history is stored in a local SQLite database
(`data/predictions.db`). SQLite is a file-based database built into Python, so there's no
server to install. All queries use `?` parameters, which protects against SQL injection.

**15. Can this replace laboratory testing?**
No. It is a decision-support tool for quickly comparing mix designs. Its average error is
about 3.5 MPa, it only knows the mixes in the dataset, and it doesn't consider factors like
cement type or curing temperature. Structural approval still requires standard laboratory
testing and engineering judgement, and the app says so in its disclaimer.

---

## Explaining the Model to Someone Without a Machine Learning Background

> Imagine you want to know how strong a new concrete mix will be, and you can ask
> **200 experienced engineers**. Each engineer has studied a slightly different pile of
> old laboratory reports, about 800 real concrete tests in total. From those reports, each
> one has built their own rules of thumb, like *"if there's a lot of cement and it has
> cured for a month, expect high strength"*, or *"lots of water and only 3 days old, expect
> it to be weak"*.
>
> You describe your mix to all 200 of them, they each give an estimate, and you take the
> **average**. Individual engineers sometimes guess wrong, but their mistakes tend to cancel
> out, so the average is reliable.
>
> That is exactly what a Random Forest is: the "engineers" are **decision trees** and the
> "rules of thumb" are yes/no questions learned from data. To check it is trustworthy, we kept
> 201 lab reports hidden from all the engineers and asked them to predict those. On average
> they were within about **3.5 MPa** of the real result.

---

## 2-Minute Presentation Script

> *(about 270 words, roughly 2 minutes at a calm pace; stage directions in italics)*

Good [morning/afternoon]. My project is **Concrete IQ**, a machine learning application
that predicts the compressive strength of concrete.

Compressive strength is the most important property of concrete, but it's normally measured
by curing samples for up to 28 days and crushing them in a laboratory. That makes it slow to
compare mix designs, and the relationship between ingredients, age and strength is too
non-linear for a simple formula.

I used the **UCI Concrete Compressive Strength dataset**: 1,030 real laboratory tests,
reduced to 1,005 after removing duplicates. Each record has seven ingredient quantities,
the curing age and the measured strength. Because strength is a continuous number, this is
a **regression** problem.

I trained a **Random Forest Regressor**, 200 decision trees whose predictions are averaged,
on 80% of the data, and kept 20% hidden for testing. On those 201 unseen mixes it achieved an
**R² of 0.912**, explaining about 91% of the variation in strength, with an average error of
**3.48 MPa**. Linear Regression only reached 0.58, which confirms the problem is non-linear.

*(Switch to the app.)* The interface is built with Streamlit. The user enters the mix in four
sections; the app validates the inputs, predicts the strength, explains the result and saves
it to a SQLite history. *(Click **Load sample mix**, then **Predict Strength**.)* Here we can
compare the prediction with the real laboratory result for a mix the model never saw.
*(Open **Model Performance**.)* Feature importance shows age and cement matter most, which
matches engineering knowledge.

Finally, this is an **estimate, not a laboratory test**: it is limited to the range of its
dataset. Future work includes model tuning, gradient boosting and factors like cement type.
Thank you.
