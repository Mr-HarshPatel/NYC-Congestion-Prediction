# NYC Congestion Prediction & Toll Analysis

**How closely did New York City's peak toll hours match high traffic volume?** Across nine weeks of Manhattan Congestion Relief Zone data, the original schedule matched observed volume labels in **84.0%** of ten-minute intervals. A simpler set of revised hours matched **91.1%**. The clearest opportunity was early in the morning. Every weekday interval from 5 to 6 a.m. fell below the study's high-volume threshold.

![Share of high-volume intervals by weekday and hour. The weekday 5 a.m. column is highlighted because all 270 intervals were below the median.](results/traffic.png)

**My contribution · Harsh Patel**  
I prepared the MTA data, evaluated six of our team's twelve models, built hourly heatmaps, and used the error analysis to develop our final recommendations. This repository consolidates the six classification experiments and the team's peak-hour comparison into a reproducible Python analysis.

## From 653,184 records to 9,072 intervals

The [MTA vehicle entry data](https://data.ny.gov/Transportation/MTA-Congestion-Relief-Zone-Vehicle-Entries-Beginni/t6yz-b64h) reports entries by crossing, vehicle class and ten-minute interval. The March 19, 2025 extract covers January 5 through March 8. I summed zone entries across 12 detection groups and six vehicle classes, excluding counts for vehicles that stayed on excluded roadways.

- **30,176,962 vehicle entries** across 63 days. A vehicle can enter more than once.
- **9,072 intervals** with a median of 3,746 entries. Intervals at or above that median count as high volume.
- **Three time features** for the models — hour, minute within the hour, and one-hot encoded day of week. Entry counts define the label and are excluded from the predictors.

Entry volume is a proxy for congestion. The study does not measure speed, delay, or travel time.

## Model comparison

All six classifiers used the same random 80/20 split with seed 42. The test set contained 1,815 intervals, including 870 high-volume intervals. Precision, recall and F1 refer to the high-volume class.

| Model | Accuracy | Precision | Recall | F1 | Errors |
|---|---:|---:|---:|---:|---:|
| Decision tree (CART) | **93.94%** | 92.04% | 95.63% | **93.80%** | 110 |
| Random Forest | 93.88% | 91.57% | 96.09% | 93.77% | 111 |
| K-nearest neighbors | 93.72% | 91.45% | 95.86% | 93.60% | 114 |
| Support vector machine | 92.73% | 89.26% | **96.44%** | 92.71% | 132 |
| Neural network | 92.56% | 91.90% | 92.64% | 92.27% | 135 |
| Gaussian Naive Bayes | 77.13% | 75.94% | 76.55% | 76.24% | 415 |

CART made the fewest total errors, just one fewer than Random Forest. Random Forest detected **836 of 870** high-volume intervals and raised 77 false alarms. The SVM detected three additional high-volume intervals at the cost of 24 more false alarms.

[Model metrics and confusion counts](results/models.csv) · [Hourly high-volume rates](results/hourly_rates.csv)

## Testing a revised toll schedule

For each schedule, I treated peak hours as a prediction of high volume and compared them with all 9,072 historical labels. The proposed schedule moves the weekday start to 6 a.m. and sets different closing hours for Saturday and Sunday. All times are local, and the end hour is exclusive.

| Day | MTA schedule during the study | Proposed peak hours |
|---|---|---|
| Monday–Friday | 5 a.m.–9 p.m. | 6 a.m.–8 p.m. |
| Saturday | 9 a.m.–9 p.m. | 10 a.m.–9 p.m. |
| Sunday | 9 a.m.–9 p.m. | 10 a.m.–5 p.m. |

| Schedule | Low volume during peak hours | High volume outside peak hours | Total mismatches | Agreement |
|---|---:|---:|---:|---:|
| Original | 1,266 | 188 | 1,454 | 83.97% |
| Proposed | 512 | 298 | 810 | 91.07% |

The revised hours eliminated 754 false peak designations but missed 110 additional high-volume intervals. That leaves **644 fewer mismatches**, a **44.3% reduction** relative to the original schedule. A pilot should pay particular attention to weekend evenings.

[Full schedule results](results/schedules.csv)

### What the comparison can establish

The schedules were evaluated on the same historical period used to develop the proposal. Their agreement rates are separate from the classifiers' test scores. The 44.3% figure describes classification errors only. Estimating effects on traffic or driver behavior would require a separate study.

The original classification protocol used the full sample median to define labels and a random split, so the same weekday and time can appear in both sets across weeks. To test future performance, reserve later weeks and calculate the threshold on training weeks alone.

## Reproduce the results

The [aggregated data](data/intervals.csv) is included. No additional download or private file path is required. Tested with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
python -m unittest -v
```

[analyze.py](analyze.py) prepares the data, trains the classifiers and evaluates both schedules. [plot.py](plot.py) generates the heatmap. Each run refreshes the CSV tables and chart in [results](results/). Small differences can occur across software versions, especially for the neural network.

To rebuild the aggregate from the original March 2025 extract, run the following from the repository root. This replaces the included interval table and reruns the analysis. Later MTA exports may contain revisions.

```bash
python analyze.py --raw "/path/to/MTA_Congestion_Relief_Zone_Vehicle_Entries__Beginning_2025_20250319.csv"
```

Data source — Metropolitan Transportation Authority, *MTA Congestion Relief Zone Vehicle Entries: Beginning 2025*, New York State Open Data. The aggregate contains only the four time fields and the summed entry count.
