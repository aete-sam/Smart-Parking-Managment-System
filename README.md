# Smart Parking: Occupancy Prediction and Slot Recommendation

A machine learning project for BS(CS) 6th semester at Bahria University, Karachi (Fall 2026). It forecasts how full a car park will be, predicts when an occupied slot will become free, and recommends a slot to a driver who is on the way.

## Project parts

| Folder | What it does | Status |
|---|---|---|
| `2_Birmingham_Forecasting` | Forecasts occupancy 30 and 60 minutes ahead | Final results |
| `3_PKLot_Forecasting` | Forecasts occupancy 15, 30 and 60 minutes ahead | Notebook ready; final run not done yet |
| `5_Dashboard_Mockup` | Dashboard design using sample data | Design only, not a working app |
| `6_Time_To_Vacancy` | Predicts whether an occupied slot will be free within 15, 30 or 60 minutes, and how many minutes are left (up to 120) | Notebook ready; final run not done yet |
| `7_Slot_Recommendation` | Recommends a slot and compares it with simple methods in a simulation | Notebook ready; run after folder 6 |

The slot detection part was made by Abdur Rehman and isn't in this repository yet. The Birmingham notebook also uses some of Abdur Rehman's ideas and explains which ones.

## How the models are tested
- **Days stay in date order.** Within each car park, test days come after training days. Nothing is shuffled across time.
- **Features only use information available when the prediction is made.**
- **Models and settings are chosen using cross-validation on training days**, not test scores. Each fold trains on earlier days and checks itself on later ones. Earlier versions of the Birmingham and PKLot forecasting notebooks used the test days, so those days aren't completely unseen. The notebooks explain this.
- **Every model is compared with simple baselines.** Small gains and results with no gain are reported too.

Each notebook lists its limitations.

## Birmingham results
Cross-validation chose **SVR** for both forecast times. This table shows the average error (MAE) in parking slots on the test days. Lower is better.

| Method | 30 min ahead | 60 min ahead |
|---|---|---|
| **SVR (chosen)** | **16.12** | **25.16** |
| XGBoost | 15.83 | 24.01 |
| Same as now | 48.46 | 89.25 |
| Same time last week | 58.57 | 58.48 |

XGBoost did slightly better on the test days, but SVR is still the chosen model because test scores aren't used to choose models. The full results are in `2_Birmingham_Forecasting/Colab_Results`.

**There are no final results yet for PKLot forecasting, time to vacancy or slot recommendation.**

## How to run the notebooks
The notebooks are designed for Google Colab and don't need a GPU. Put each notebook's data files in its working folder, then choose **Runtime → Run all**.

| Order | Notebook | Files needed |
|---|---|---|
| Any time | `2_Birmingham_Forecasting/Module2_Birmingham_Combined.ipynb` | `dataset.csv` |
| 1 | `3_PKLot_Forecasting/Module2_PKLot_Fixed.ipynb` | `pklot_xml.zip` |
| 2 | `6_Time_To_Vacancy/Module3_Time_To_Vacancy.ipynb` | `pklot_slot_status.csv` |
| 3 | `7_Slot_Recommendation/Module4_Slot_Recommendation.ipynb` | `pklot_slot_status.csv`, `pklot_xml.zip` and `time_to_vacancy_outputs.zip` |

Notebook 1 creates `pklot_slot_status.csv`, and notebook 2 creates `time_to_vacancy_outputs.zip`.

## Data
The dataset files aren't included in this repository:
- **Birmingham:** download the dataset from [UCI Parking Birmingham](https://archive.ics.uci.edu/dataset/482/parking+birmingham) and use its CSV as `dataset.csv`.
- **PKLot:** download the dataset from the [official PKLot page](https://web.inf.ufpr.br/vri/databases/parking-lot-database/). Put only its XML files in `pklot_xml.zip`, keeping the folder structure. The PKLot notebook explains how.

Check each dataset's terms of use and cite its authors.

## Using the saved Birmingham models
The models were saved using Python 3.13 and the library versions in `2_Birmingham_Forecasting/Colab_Results/requirements.txt`. Only load `.joblib` files from people you trust, because they can run code when opened.
