# Smart Parking: Occupancy Prediction and Slot Recommendation

A machine learning project for BS(CS) 6th semester at Bahria University, Karachi (Fall 2026). It forecasts how full a car park will be, predicts when an occupied slot will become free, and recommends a slot to a driver who is on the way.

## Project parts

| Folder | What it does | Status |
|---|---|---|
| `2_Birmingham_Forecasting` | Forecasts occupancy 30 and 60 minutes ahead | Final results |
| `3_PKLot_Forecasting` | Forecasts occupancy 15, 30 and 60 minutes ahead | Final results |
| `5_Dashboard_Mockup` | Dashboard design using sample data | Design only, not a working app |
| `6_Time_To_Vacancy` | Predicts whether an occupied slot will be free within 15, 30 or 60 minutes, and how many minutes are left (up to 120) | Final results |
| `7_Slot_Recommendation` | Recommends a slot and compares it with simple methods in a simulation | Final results |
| `8_Dashboard` | Streamlit and SQLite dashboard that replays the PKLot test days | Ready; database included |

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

## PKLot forecasting results
Cross-validation chose **Random Forest (Δ)** at all three forecast times. Δ means that it predicts the change from the current occupancy. This table shows the average error (MAE) in parking slots on the test days. Lower is better.

| Method | 15 min ahead | 30 min ahead | 60 min ahead |
|---|---|---|---|
| **Random Forest (Δ) (chosen)** | **1.53** | **2.43** | **3.59** |
| XGBoost | 1.59 | 2.23 | 3.66 |
| XGBoost (Δ) | 1.69 | 2.81 | 3.31 |
| Same as now | 2.26 | 4.04 | 7.26 |
| Typical for this time | 9.11 | 9.17 | 9.08 |

Random Forest (Δ)'s error is **32%, 40% and 51% lower** than "same as now", the stronger of the two baselines. That's 2.9%, 4.4% and 6.5% of capacity.

- **The choice was close.** In cross-validation, Random Forest (Δ)'s error was only 0.8%, 1.4% and 1.9% lower than XGBoost (Δ)'s. At 60 minutes, it was better in only 2 of 5 folds. Some of XGBoost (Δ)'s best settings were at the edge of their ranges, so it may be slightly under-tuned.
- **Other models did better on some tests.** On the test days, XGBoost had a lower error at 30 minutes, and XGBoost (Δ) did at 60 minutes. The chosen model stays the same because test scores aren't used to choose models.
- **Tuning improved the cross-validation scores, but didn't always help on the test days.** For example, Random Forest (Δ)'s 60-minute test error was 3.18 with its earlier settings and 3.59 after tuning. With so few days, and some nearly empty weekdays in validation, cross-validation and test results can differ. Going back would mean using test scores to choose the settings.
- **The test days aren't completely unseen.** Earlier versions used them to choose between models.

The full results are in `3_PKLot_Forecasting/Colab_Results`. The notebook there lists more limitations.

## Time-to-vacancy results
Cross-validation chose **XGBoost** for all four predictions, although Random Forest's cross-validation scores were very close. XGBoost is compared with the baseline that had the best cross-validation score: the average for the same lot, weekday/weekend and hour. Lower scores are better.

| Prediction (test days) | XGBoost | Baseline | Improvement | Rough 95% range |
|---|---|---|---|---|
| Free within 15 min (Brier score) | 0.0414 | 0.0423 | 2.3% | 1.1% to 4.7% |
| Free within 30 min (Brier score) | 0.0737 | 0.0758 | 2.8% | 1.7% to 4.3% |
| Free within 60 min (Brier score) | 0.1244 | 0.1275 | 2.5% | 1.4% to 4.2% |
| Minutes left, up to 120 (RMSE) | 30.93 | 31.58 | 2.1% | 1.4% to 3.1% |

**The improvement is small but fairly consistent.** XGBoost was better on 16 to 19 of the 19 test days, depending on the prediction. The ranges are rough because there are few test days.

- **It's only slightly better than guessing which slot will free up first.** Its same-moment AUC was 0.54 to 0.58, where 0.50 is guessing. In the feature check for the 60-minute model, the time and day mattered most.
- **For minutes left, always predicting each lot's median gives the lowest MAE** (18.5, compared with 23.0 for XGBoost). Each lot's median is 120, the highest possible value, and so are 69.5% of the test targets. RMSE was chosen as the main score before any models were trained.
- The test days hadn't been used to score vacancy models before this run, but the forecasting notebooks had already used them.

The full results are in `6_Time_To_Vacancy/Colab_Results`.

## Slot recommendation results
This is a **simulation using recorded days, not a trial with real drivers**. A driver asks for a slot 15, 30 or 60 minutes before arriving. The model chooses the slot with the highest predicted chance of being free on arrival. It uses the time-to-vacancy models for occupied slots and a new model for free slots, which predicts whether they'll still be free. Cross-validation chose XGBoost for the new model.

The main result is the **hit rate in busy requests**: how often the chosen slot was free when the driver arrived, when 10 or fewer slots were free at the time of the request. The best simple method in cross-validation chose the slot that had been free longest or, if the lot was full, occupied longest.

| Driver arrives in | Model | Best simple method | Difference | Rough 95% range | Closest free slot |
|---|---|---|---|---|---|
| 15 min | **38.0%** | 35.2% | +2.8 points | +0.3 to +5.6 | 30.2% |
| 30 min | **30.1%** | 28.5% | +1.7 points | −0.8 to +4.4 | 22.4% |
| 60 min | **28.8%** | 23.8% | +4.9 points | +2.2 to +8.0 | 18.8% |

- **The model had the highest hit rate at all three times**, but the difference at 30 minutes could be due to chance. Each comparison uses 273 to 301 busy requests from 14 test days. The model had a higher hit rate on 8, 6 and 9 of those days.
- **The model reduced waits.** Its average wait was 2.6 to 4.2 minutes shorter than the best simple method's. Waits are capped at 60 minutes and assume the driver waits for that slot.
- **Its choices were much further from the destination.** On average, they were about 39% of the longest distance between two slots in the lot, compared with about 15% for the closest free slot. Distances are measured in image pixels.
- **Full lots are still hard.** The model's hit rate was only 4% to 5% when a lot was full.
- **The test gains were bigger than in cross-validation**, where they were 0.9, 2.6 and 0.2 points. With so few busy test days, the test results may be optimistic.
- **The new model predicts whether free slots stay free better than the baselines**: its Brier scores were 18% to 29% lower than the best baseline's. Some of its settings were at the edge of their ranges, so it may be slightly under-tuned.

The full results and the simulation's assumptions are in `7_Slot_Recommendation/Colab_Results`.

## Dashboard
`8_Dashboard/Module5_Dashboard_Data.ipynb` uses the saved models to make predictions for the PKLot test days. It checks 13 results against the notebooks, then saves everything in a SQLite database. `8_Dashboard/app.py` replays those days in Streamlit: a slot map, forecasts, the three best slots for a driver on the way, and parking sessions with example fees. `8_Dashboard/README.md` explains how to run it. The database, `8_Dashboard/dashboard_data.db`, is included. It contains slot positions and occupied/vacant labels taken from the [PKLot dataset](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) (de Almeida et al., 2015, *PKLot: a robust dataset for parking lot classification*, Expert Systems with Applications, 42(11)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We converted the labels to tables and added parking sessions and our models' predictions.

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
