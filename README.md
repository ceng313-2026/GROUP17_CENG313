# GROUP17_CENG313

**Group ID:** GROUP17_CENG313  
**Kaggle Competition:** [CMI – Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data)

## Group Members
| Name | Student ID | GitHub |
|---|---|---|
| Neslihan Sandıkcı | 23118080063 | [@nesli11](https://github.com/nesli11) |
| Feyza Öztürk | 24118080068 | [@FeyzaOzturk](https://github.com/FeyzaOzturk1) |

## Dataset
Data from a wrist-worn device: accelerometer and rotation (IMU), 5 thermopile and 5 Time-of-Flight sensors.
`train.csv` has 574,945 rows (time steps) in 8,151 sequences from 81 participants. Each sequence is one of 18 gestures:
8 body-focused repetitive behaviors (BFRB, e.g. hair pulling, skin pinching) and 10 everyday gestures.
About half of the hidden test sequences are IMU-only, but 98.8% of the training sequences have all sensors.
Metric: Hierarchical F1 = average of binary F1 (BFRB vs not) and macro F1 over the 8 BFRB gestures + one non-target class.

## Approach
- **Assignment 1:** EDA, mean/std features per sequence, Random Forest baseline with a subject-grouped split.
- **Assignment 2:** we first showed that the baseline drops from 0.681 to 0.402 on IMU-only data, then built a new pipeline:
  - motion features (gravity-free acceleration, angular velocity, jerk, frequency), 4 time parts per sequence, ToF summary features
  - two models: one for all sensors, one IMU-only
  - data corrections: mirroring left-handed participants, removing two participants who wore the device upside down from training
  - gradient boosting + Extra Trees, compared with 5-fold subject-grouped cross-validation

## Results
| Model | All sensors | IMU only | Average (5-fold) |
|---|---|---|---|
| Old best (v2 features + augmentation, RF) | 0.719 | 0.647 | 0.683 |
| Final (boosting + Extra Trees, two models) | 0.818 | 0.752 | 0.785 |

## Current Kaggle Score and Submission History
| Date | Assignment | Model | Public | Private |
|---|---|---|---|---|
| 13.11.2026 | Assignment 1 | Random Forest baseline | 0.571 | 0.553 |
| 28.12.2026 | **Assignment 2** | Boosting + Extra Trees, separate IMU-only model | **0.788** | **0.785** |

Both are late submissions (the competition is closed). Our 5-fold validation average for the final model was 0.785, the same as the Kaggle private score.

## Progress Log
| Date | Work |
|---|---|
| 12.11.2026 | Assignment 1 notebook: problem definition, data overview, EDA |
| 13.11.2026 | Preprocessing, Random Forest baseline, competition metric in `src/utils.py`, first Kaggle submission |
| 28.12.2026 | IMU-only evaluation, richer features (v2), augmentation with thm/ToF removed |
| 28.12.2026 | New motion / time-part / ToF features, separate IMU-only model, 5-fold validation, error analysis |
| 28.12.2026 | Data corrections, boosting + Extra Trees, Assignment 2 Kaggle submission |
| 29.12.2026 | Final notebook: merged experiments, restart and run all, README update |

Both are late submissions (the competition is closed). Our 5-fold validation average for the final model was 0.785, the same as the Kaggle private score.

## Progress Log
| Date | Work |
|---|---|
| 12.11.2026 | Assignment 1 notebook: problem definition, data overview, EDA |
| 13.11.2026 | Preprocessing, Random Forest baseline, competition metric in `src/utils.py`, first Kaggle submission |
| 28.12.2026 | IMU-only evaluation, richer features (v2), augmentation with thm/ToF removed |
| 28.12.2026 | New motion / time-part / ToF features, separate IMU-only model, 5-fold validation, error analysis |
| 29.12.2026 | Data corrections, boosting + Extra Trees, Assignment 2 Kaggle submission, final notebook |
## How to Download the Data
1. Go to the [competition data page](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/data) and accept the competition rules.
2. Download the dataset files (`train.csv`, `train_demographics.csv`, `test.csv`, `test_demographics.csv`).
3. Place the downloaded files into the `data/` directory in the project root.

## How to Run the Notebooks
1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `assignment1_eda_baseline.ipynb` and `assignment2_solution.ipynb`.

