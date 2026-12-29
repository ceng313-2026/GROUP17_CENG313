# GROUP17_CENG313

**Group ID:** GROUP17_CENG313  
**Kaggle Competition:** [CMI – Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data)

## Group Members
| Name | Student ID | GitHub |
|---|---|---|
| Neslihan Sandıkcı | 23118080063 | [@nesli11](https://github.com/nesli11) |
| Feyza Öztürk | 24118080068 | [](https://github.com/FEYZA_KULLANICI_ADI) |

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

## Current Kaggle Score
| Assignment | Model | Public | Private |
|---|---|---|---|
| Assignment 1 | Random Forest baseline | 0.571 | 0.553 |
| **Assignment 2** | Boosting + Extra Trees, separate IMU-only model | **0.788** | **0.785** |

Both are late submissions. Our 5-fold validation average for the final model was 0.785, close to the Kaggle score.
