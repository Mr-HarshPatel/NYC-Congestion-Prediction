# NYC Congestion Prediction & Toll Analysis

**Can the day and time tell us when traffic entering Manhattan will be heavy?** I compared six classifiers using nine weeks of Metropolitan Transportation Authority (MTA) records, then tested how closely peak toll hours matched the observed traffic volumes.

The clearest finding came from **weekday mornings**. Peak tolls started at 5 a.m., yet **0 of 270** ten-minute intervals between 5 and 6 a.m. reached the high-volume threshold. In the next hour, **224 of 270** did.

[See real predictions](#prediction-examples) · [Explore the data](#data-preparation) · [Compare models](#model-results) · [Review toll hours](#toll-schedule) · [Run the analysis](#reproduce-the-project)

![Heatmap of the share of ten-minute intervals with at least 3,746 entries by day and hour. The highlighted weekday 5 a.m. column is entirely below the threshold.](results/traffic.png)

Each cell summarizes 54 observations across nine weeks. Darker cells indicate that a larger share of those intervals had high volume. [View all 168 hourly rates](results/hourly_rates.csv).

| Question | Finding | Evidence |
|---|---|---|
| What did the project cover? | 30,176,962 entries into the Congestion Relief Zone (CRZ) across 63 days | [9,072 aggregated intervals](data/intervals.csv) |
| Which classifier made the fewest errors? | CART correctly classified 1,705 of 1,815 test intervals, or **93.94%** | [Six-model comparison](results/models.csv) |
| How often did Random Forest detect high volume? | It flagged 836 of 870 high-volume test intervals, or **96.09% recall** | [Error analysis](#where-the-model-was-wrong) |
| How closely did revised toll hours fit the data? | **44.3% fewer mismatches** between peak hours and volume labels across all nine weeks | [Schedule comparison](results/schedules.csv) |

**My contribution · [Harsh Patel](https://github.com/Mr-HarshPatel)**  
I prepared the MTA data, implemented and evaluated six of our team's twelve models, built the day-by-hour heatmaps, and helped turn the error analysis into recommendations for peak toll hours. This repository covers those six supervised classifiers and the schedule comparison.

**Tools** · Python 3.12, pandas, NumPy, scikit-learn, Matplotlib and unittest

## Prediction examples

At **7 p.m.** on Monday, March 3, and Friday, March 7, the same peak toll rule applied. Would a model that only knows the weekday, hour and minute give them the same label?

| Ten-minute interval in New York | Toll designation | Random Forest prediction | Observed entries | Actual class |
|---|---|---|---:|---|
| Mon, Mar 3 · 7:00–7:10 p.m. | Peak | **Low** | 3,640 | Low |
| Fri, Mar 7 · 7:00–7:10 p.m. | Peak | **High** | 4,494 | High |

The model correctly distinguished the two evenings. Friday had **854 more entries** in the same ten-minute window. The observed count determines the answer used for evaluation. The model never receives that count as an input.

<details>
<summary><strong>Try a harder example</strong> — two Fridays at 10:30 p.m.</summary>

The forest predicted high volume for both dates. Which prediction was correct?

| Test interval | Model inputs | Observed entries | Correct label | Outcome |
|---|---|---:|---|---|
| January 10 | Friday, 22, 30 | 3,506 | Low | False positive |
| February 14 | Friday, 22, 30 | 3,932 | High | True positive |

Both rows have identical model inputs. The model learns a recurring weekly pattern and has no information about conditions on a particular date. It cannot distinguish these two Fridays.

</details>

All four examples come from the held-out test set. [Recreate the predictions or try a different time](#run-a-prediction).

## Data preparation

### Project scope

The team studied Manhattan’s Congestion Relief Zone at and below 60th Street. The program aims to reduce traffic and fund transit improvements. Our analysis focused on one practical decision within that broader policy. **Which hours consistently have enough entries to match the high-volume label?**

The location of a crossing matters when counting entries. A vehicle that stays on an excluded roadway such as the FDR Drive can appear in the source file without contributing to the zone count. The worked example below shows how counting those vehicles would change a prediction target.

### Source and unit of analysis

The [MTA Congestion Relief Zone Vehicle Entries dataset](https://data.ny.gov/Transportation/MTA-Congestion-Relief-Zone-Vehicle-Entries-Beginni/t6yz-b64h) records entries by location, vehicle class and ten-minute block. The March 19, 2025 extract covers **January 5 through March 8, 2025**, inclusive. All times in this analysis are New York local time.

The raw file contains **653,184 rows and 14 columns**. A row represents a count for one detection group and vehicle class during a time block. A single vehicle may enter more than once. Traffic volume is a proxy for congestion here. The data does not measure travel speed, trip duration or driver delay.

### Cleaning and validation

| Step | What the analysis does | Why it matters |
|---|---|---|
| Select columns | Read `Toll Date`, `Toll Week`, `Day of Week`, `Hour of Day`, `Minute of Hour` and `CRZ Entries`. | Retains the date filter, grouping keys and count. |
| Parse and filter | Parse dates in month/day/year format and keep the nine study weeks. | Keeps later observations out of the historical comparison. |
| Check missing data | Treat `?` as missing and reject empty or incomplete selected data. | An unreported count could make a busy interval look quiet. |
| Preserve zeros | Keep explicitly recorded zero counts. | A class with no entries in a particular interval still has a valid observation. |
| Separate traffic streams | Sum only `CRZ Entries`. Leave out `Excluded Roadway Entries`. | Vehicles staying on excluded roadways do not enter the study total. |
| Aggregate and verify | Group by week, weekday, hour and minute. Require 9,072 unique, complete interval keys. | Each model receives one observation per ten-minute block across the zone. |

<details>
<summary><strong>Raw data audit and a worked aggregation</strong></summary>

The original extract contained **zero missing cells** and **zero duplicate rows**. The combination of time block, detection group and vehicle class was unique. Its 172,494 zero-entry rows were retained. No imputation or outlier trimming was needed for the benchmark.

Each of the 9,072 time blocks contains 12 detection groups × 6 vehicle classes = 72 source rows. These counts reconcile in two ways.

- 653,184 source rows ÷ 72 rows per block = **9,072 observations**.
- 63 days × 24 hours × 6 blocks per hour = **9,072 observations**.

For Monday, March 3 at 7 p.m., summing across the 12 detection groups gives the following totals.

| Vehicle class | Zone entries |
|---|---:|
| Cars, pickups and vans | 1,946 |
| Single-unit trucks | 67 |
| Multi-unit trucks | 7 |
| Buses | 58 |
| Motorcycles | 14 |
| Taxis and for-hire vehicles | 1,548 |
| **Total** | **3,640** |

A separate **633 excluded-roadway entries** were recorded in that block. Adding them would have produced 4,273 and changed the label from low to high.

The raw-file audit describes this specific extract. The automated checks in [analyze.py](analyze.py) cover the selected fields and final interval table. The repository includes the compact aggregate, so reproducing the vehicle-class breakdown requires the original export.

</details>

### Target definition

The median across all 9,072 intervals was **3,746 entries**. The classification benchmark used this threshold to turn the observed count into a binary label.

| Label | Rule | Intervals |
|---|---|---:|
| 0 · Low volume | Fewer than 3,746 entries | 4,534 |
| 1 · High volume | At least 3,746 entries | 4,538 |

All three intervals exactly at the median belong to the high-volume class. Counts ranged from 511 to 5,994. The threshold describes this sample and has no official status in MTA policy.

### Feature engineering

| Input | Representation | Example for Monday at 7 p.m. |
|---|---|---|
| Hour of day | Integer from 0 to 23 | 19 |
| Minute of hour | One of 0, 10, 20, 30, 40 or 50 | 0 |
| Day of week | Six binary indicators with Friday as the reference category | Monday = 1, other indicators = 0 |

The three source fields produce **eight model inputs**. One-hot encoding lets the models distinguish weekdays without assuming a numerical distance between them. The week is used for grouping and chronological evaluation. The entry count, assigned toll period and calendar date are excluded from the predictors.

KNN and SVM use `StandardScaler` inside scikit-learn pipelines. The scaler learns its parameters on the training rows before transforming the test rows.

## Model results

The six models used the same **7,257 training rows** and **1,815 test rows**. A random 80/20 split with seed 42 produced 945 low-volume and 870 high-volume test intervals. The training set contained all 1,008 distinct combinations of weekday, hour and ten-minute block. This experiment measures how well a recurring pattern holds across weeks.

| Classifier | Accuracy | Precision | Recall | F1 | Errors |
|---|---:|---:|---:|---:|---:|
| Decision tree (CART) | **93.94%** | **92.04%** | 95.63% | **93.80%** | **110** |
| Random Forest | 93.88% | 91.57% | 96.09% | 93.77% | 111 |
| K-nearest neighbors (KNN) | 93.72% | 91.45% | 95.86% | 93.60% | 114 |
| Support vector machine (SVM) | 92.73% | 89.26% | **96.44%** | 92.71% | 132 |
| Neural network (MLP) | 92.56% | 91.90% | 92.64% | 92.27% | 135 |
| Gaussian Naive Bayes | 77.13% | 75.94% | 76.55% | 76.24% | 415 |

**Which model would I use?** CART is a good starting point for explaining the timing rules. It made one fewer error than Random Forest, too small a gap to call a decisive win. If the priority is catching busy intervals, SVM detected three more than Random Forest but raised 24 more false alarms. Those costs matter more than small differences in overall accuracy.

<details>
<summary><strong>How each model was configured and what it tests</strong></summary>

| Model | Configuration in [analyze.py](analyze.py) | Question |
|---|---|---|
| CART | Gini splits, no explicit depth limit | Can a sequence of weekday and time cutoffs separate low from high volume? |
| Random Forest | 100 decision trees, bootstrap samples | Does combining trees smooth out variation in the timing rules? |
| KNN | Five nearest neighbors, standardized inputs | Do similar times on similar days tend to have the same label? |
| SVM | Radial basis function kernel, standardized inputs | Can a nonlinear boundary capture morning and evening transitions? |
| MLP | Two hidden layers of 32 and 16 units, ReLU, Adam, up to 300 iterations | Can a neural network learn interactions between day and time? |
| Gaussian Naive Bayes | Class-specific Gaussian feature distributions | How far can a simple model get if it treats features as independent within each class? |

These are fixed configurations. The project did not perform a hyperparameter search. The metrics describe the runs in this repository.

</details>

<details>
<summary><strong>Confusion counts and metric definitions</strong></summary>

High volume is the positive class. Each row below accounts for all 1,815 test intervals.

| Model | True low | False high | Missed high | True high | Predicted high |
|---|---:|---:|---:|---:|---:|
| CART | 873 | 72 | 38 | 832 | 904 |
| Random Forest | 868 | 77 | 34 | 836 | 913 |
| KNN | 867 | 78 | 36 | 834 | 912 |
| SVM | 844 | 101 | 31 | 839 | 940 |
| MLP | 874 | 71 | 64 | 806 | 877 |
| Gaussian Naive Bayes | 734 | 211 | 204 | 666 | 877 |

- **Accuracy** measures the share of all predictions that were correct.
- **Precision** measures how many predicted high-volume intervals were actually high.
- **Recall** measures how many observed high-volume intervals the model detected.
- **F1** is the harmonic mean of precision and recall.

The MLP and Naive Bayes each predicted 877 high-volume intervals, close to the actual 870. They made 135 and 415 errors respectively. Comparing the total number of predictions hides which time blocks each model missed.

[Download the full metrics table](results/models.csv)

</details>

### Where the model was wrong

For Random Forest, **1,704 predictions were correct**. Its 111 errors fall into two groups.

| Observed volume | Predicted low | Predicted high |
|---|---:|---:|
| Low | 868 correct | 77 false alarms |
| High | 34 missed | 836 correct |

**Evening transitions were difficult.** From 8 to 10 p.m., the forest misclassified 29 of 157 intervals (18.5%). For the remaining hours it misclassified 82 of 1,658 (4.9%).

**The median makes borderline cases sensitive to one entry.** On March 7, the 10 p.m. interval had 3,746 entries and the 10:30 p.m. interval had 3,745. They received opposite labels. The forest got both wrong. Across the test set, 44 of its 111 mistakes fell within 100 entries of the threshold.

### What the team learned from unsupervised models

The team also explored the following approaches in the original class presentation. These experiments informed the choice of a supervised task and are separate from the six-model script.

| Method | Setup | Finding |
|---|---|---|
| Isolation Forest | 100 trees, 256 samples per tree, 0.5% expected anomaly fraction | The team inspected unusual intervals by hour, day, week and minute. Some low counts appeared late at night, already outside peak hours. The final benchmark retained all 9,072 intervals. |
| K-means | Two clusters using scaled calendar and time fields | Each group contained a mix of high and low traffic. One contained 2,175 high and 2,361 low intervals. |
| Hierarchical clustering | Two groups, Euclidean distance, average linkage | The larger group contained 3,223 high and 3,229 low intervals. Cluster membership provided little separation. |

The clustering notebooks counted the three median ties as low volume. The six supervised classifiers count them as high. The cluster counts describe that earlier exploratory analysis.

## Toll schedule

The presentation asked whether one set of weekday hours and two weekend rules could capture much of the observed pattern while remaining easy to communicate. The study compares **when peak pricing applies**. Actual charges also depend on factors such as vehicle class, crossing, exemptions and the payment arrangement. The analysis does not estimate individual tolls or revenue.

For each interval, the rule predicts high volume during peak hours and low volume outside them. The end time is exclusive. For example, a 6 a.m.–8 p.m. window includes the block starting at 7:50 p.m. and excludes the block starting at 8 p.m.

| Day | MTA hours during the study | Proposed peak hours | Change per week |
|---|---|---|---:|
| Monday–Friday | 5 a.m.–9 p.m. | 6 a.m.–8 p.m. | −10 hours |
| Saturday | 9 a.m.–9 p.m. | 10 a.m.–9 p.m. | −1 hour |
| Sunday | 9 a.m.–9 p.m. | 10 a.m.–5 p.m. | −5 hours |
| **Weekly total** | **104 hours** | **88 hours** | **−16 hours** |

### What changed in the historical comparison

Both rules were compared against **all 9,072 intervals**, including the weeks used to propose the changes. Changes in the table use unrounded rates. The classifier table above uses only the 1,815 test rows.

| Measure | Original hours | Proposed hours | Change |
|---|---:|---:|---:|
| High volume inside peak hours | 4,350 | 4,240 | −110 |
| Low volume inside peak hours | 1,266 | 512 | −754 |
| High volume outside peak hours | 188 | 298 | +110 |
| Low volume outside peak hours | 3,268 | 4,022 | +754 |
| **Total mismatches** | **1,454** | **810** | **−644** |
| **Agreement with observed volume** | **83.97%** | **91.07%** | **+7.10 percentage points** |
| Recall for high volume | 95.86% | 93.43% | −2.42 percentage points |

The proposal moved 864 intervals out of peak hours. That corrected 754 false peak designations and introduced 110 missed high-volume intervals. The net reduction in mismatches was **(1,454 − 810) ÷ 1,454 = 44.3%**. This result measures how well the schedule matched the historical labels. It does not establish a reduction in congestion, delays or toll payments.

<details>
<summary><strong>Which changes account for the improvement?</strong></summary>

| Hours removed from peak pricing | Low-volume blocks correctly reclassified | High-volume blocks newly missed |
|---|---:|---:|
| Weekdays, 5–6 a.m. | 270 | 0 |
| Weekdays, 8–9 p.m. | 236 | 34 |
| Saturday, 9–10 a.m. | 45 | 9 |
| Sunday, 9–10 a.m. | 54 | 0 |
| Sunday, 5–9 p.m. | 149 | 67 |
| **Total** | **754** | **110** |

The weekday morning change corrects the most mismatches without adding any new ones. Shortening the Sunday evening window accounts for 67 of the 110 additional misses. On Fridays, 25 of 54 intervals from 8 to 9 p.m. were high volume, compared with zero on Mondays and Tuesdays. A single weekday closing hour hides this variation.

</details>

**Recommendation.** Evaluate a later weekday start first. Test evening changes separately and monitor traffic before and after each cutoff, especially Thursday through Saturday nights. Drivers could shift trips toward newly discounted periods. The historical records cannot tell us how large that response would be.

[Inspect the schedule metrics](results/schedules.csv) · [See the hourly evidence](results/hourly_rates.csv)

## Reproduce the project

Use Python 3.12 and the versions in [requirements.txt](requirements.txt). The repository includes the aggregate needed for training. On macOS or Linux, run these commands in Terminal. If you already have a local copy, start inside the project folder and skip the first two lines.

```bash
git clone https://github.com/Mr-HarshPatel/NYC-Congestion-Prediction.git
cd NYC-Congestion-Prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
python -m unittest -v
```

The script trains the six classifiers, prints the evaluation tables and refreshes the four files in [results](results/). Models train in memory. A saved model or a running server is unnecessary.

| File | Purpose |
|---|---|
| [analyze.py](analyze.py) | Read and validate intervals, construct features, train models, compare schedules and export metrics |
| [plot.py](plot.py) | Draw the weekday-by-hour heatmap |
| [data/intervals.csv](data/intervals.csv) | Five-column input table with nine weeks of ten-minute counts |
| [results/models.csv](results/models.csv) | Classifier metrics and confusion counts |
| [results/schedules.csv](results/schedules.csv) | Original and proposed toll schedule metrics |
| [results/hourly_rates.csv](results/hourly_rates.csv) · [traffic.png](results/traffic.png) | The 7 × 24 matrix and its visualization |
| [test_analysis.py](test_analysis.py) | Three checks for totals and labels, the weekday 5 a.m. finding, and both schedules' error counts |

<details>
<summary><strong>Rebuild the interval table from the original MTA file</strong></summary>

The following optional command **replaces the local aggregate and regenerates the results**. Update the quoted path to point to the original export. The included interval table is the simplest way to reproduce the published numbers because later exports may contain revisions.

```bash
python analyze.py --raw "$HOME/Downloads/MTA_Congestion_Relief_Zone_Vehicle_Entries__Beginning_2025_20250319.csv"
```

The expected interval count is 9,072 and the expected entry total is 30,176,962. If either changes, check the date range and the source version before interpreting model differences.

</details>

### Run a prediction

After setup, paste the following example into Terminal from the repository root. Change `slot` to any English weekday, hour from 0 to 23 and minute in 10-minute steps. The snippet retrains Random Forest using the same split as the project and prints the observed counts for matching test rows.

<details>
<summary><strong>Show the runnable prediction example</strong></summary>

```bash
python - <<'PY'
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from analyze import DATA, SEED, prepare

slot = ("Monday", 19, 0)
df, y = prepare(pd.read_csv(DATA, parse_dates=["Toll Week"]))
fields = ["Hour of Day", "Day of Week", "Minute of Hour"]
X = pd.get_dummies(df[fields], drop_first=True, dtype=float)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
model = RandomForestClassifier(n_estimators=100, random_state=SEED)
model.fit(X_train, y_train)

day, hour, minute = slot
mask = (df["Day of Week"].eq(day) & df["Hour of Day"].eq(hour)
        & df["Minute of Hour"].eq(minute))
if not mask.any():
    raise ValueError("Use an English weekday and a valid ten-minute slot.")
query = X.loc[mask].iloc[[0]]
print(slot, "High" if model.predict(query)[0] else "Low")
rows = df.loc[mask & df.index.isin(X_test.index), ["Toll Week", "CRZ Entries"]]
print(rows.assign(actual=y_test.loc[rows.index].map({0: "Low", 1: "High"})))
PY
```

Try `("Monday", 19, 0)`, `("Friday", 19, 0)` and `("Friday", 22, 30)`. The predictions are **Low**, **High** and **High**. `Toll Week` identifies the Sunday starting each observation's week. A time can have multiple matching test rows or none.

</details>

## How well does the model transfer to later weeks?

The original benchmark uses a random split and the full-sample median. To check performance on later dates, the following supplementary comparison uses the first seven weeks for training and the final two for testing. The code below reproduces this additional check. The slide results and saved model table use the original split.

The first 7,056 intervals set a training-only median of **3,715 entries**. The last 2,016 intervals span February 23 through March 8.

| Method on the same final two weeks | Accuracy | False alarms | Missed high-volume intervals |
|---|---:|---:|---:|
| Original MTA peak hours | 86.95% | 190 | 73 |
| Majority label for each weekly time slot | 95.29% | 12 | 83 |
| Random Forest | 95.29% | 12 | 83 |

The weekly lookup and the forest tied on these metrics. The lookup assigns a high label if at least four of the seven matching training intervals were high. Seven historical observations per time slot captured much of the recurring pattern. For this period, the simpler lookup is a useful benchmark for deciding whether additional model complexity helps. The new threshold and different dates mean these scores cannot be read as an improvement over the random split.

<details>
<summary><strong>Reproduce the chronological comparison</strong></summary>

Run this from the project root with the same environment active. It prints the additional results without changing the files in `results/`.

```bash
python - <<'PY'
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from analyze import DATA, SEED, metrics, schedules

df = pd.read_csv(DATA, parse_dates=["Toll Week"])
test = df["Toll Week"] >= "2025-02-23"
train = ~test
fields = ["Hour of Day", "Day of Week", "Minute of Hour"]
threshold = df.loc[train, "CRZ Entries"].median()
y = df["CRZ Entries"].ge(threshold).astype(int)
X_train = pd.get_dummies(df.loc[train, fields], drop_first=True, dtype=float)
X_test = pd.get_dummies(df.loc[test, fields], dtype=float)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
forest = RandomForestClassifier(n_estimators=100, random_state=SEED)
forest.fit(X_train, y[train])

rates = df.loc[train].assign(high=y[train]).groupby(fields)["high"].mean()
slot_keys = pd.MultiIndex.from_frame(df.loc[test, fields])
lookup = rates.loc[slot_keys].ge(0.5).to_numpy()
scores = {
    "Original toll hours": schedules(df.loc[test], y[test]).iloc[0].to_dict(),
    "Weekly lookup": metrics(y[test], lookup),
    "Random Forest": metrics(y[test], forest.predict(X_test)),
}
print("Training median", threshold)
print(pd.DataFrame(scores).T[["accuracy", "fp", "fn"]].round(6))
PY
```

</details>

## Limitations and next steps

- **Seasonality.** Nine winter weeks cannot establish a year-round schedule. Repeat the comparison over additional seasons with rolling weekly test periods.
- **Unobserved events.** Weather, holidays, road closures and special events may explain some errors. Test features that would be available before the interval starts.
- **Geography.** A zone total can hide very different conditions at individual crossings. Compare crossing-level models with the zone-wide benchmark.
- **Policy effects.** Test how traffic shifts when toll boundaries change. Add travel time or speed measurements before drawing conclusions about congestion relief.

## Sources and project notes

- [MTA vehicle entries on New York State Open Data](https://data.ny.gov/Transportation/MTA-Congestion-Relief-Zone-Vehicle-Entries-Beginni/t6yz-b64h) and the [field definitions](https://data.ny.gov/api/views/t6yz-b64h/files/39ebff9e-cbd5-4a6c-8232-1a1bf778e72b?download=true&filename=MTA_CongestionReliefZoneVehicleEntries_DataDictionary.pdf).
- Team presentation, *NYC Congestion Relief Zone Analysis*. Slides 2–5 cover the zone and data, 6–11 and 18–29 cover the classifiers, 12–17 cover anomaly detection and clustering, and 30–36 cover the schedules, heatmaps and adaptation risks.

<details>
<summary><strong>How the slide results relate to this implementation</strong></summary>

The original deck describes several stages of the project. The tables above follow the executable settings and the included snapshot.

- The deck estimates roughly 2% missing data. The supplied March export contains no missing values. The final classifier inputs are time fields after aggregation across vehicle classes and regions.
- The slides describe a single 100-unit neural network. The final notebook and script use hidden layers of 32 and 16. Both runs round to 93% accuracy, with different confusion counts.
- KNN produced 912 predicted high intervals in the pinned environment and 917 in the slide chart. Both round to 94% accuracy. Use the included metrics file for this run.
- The Sunday schedule summary specifies a 5 p.m. end, while a sentence on slide 34 says 6 p.m. The pricing notebook and the slide 35 totals agree with **5 p.m.**.

</details>
