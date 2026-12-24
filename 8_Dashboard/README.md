# Smart Parking dashboard

A Streamlit app that **replays the PKLot test days** with the project's saved predictions:

- **Live Monitor:** a slot map you can click, occupancy forecasts 15, 30 and 60 minutes ahead, and the three best slots for a driver who is on the way
- **Sessions and Fees:** completed parking sessions with an example fee
- **CNN Parking Camera:** a recorded slot detection demo from a different car park (files in `9_CNN_Occupancy_Detection`)
- **About the Models:** results, limitations, and checks against the notebooks

The app stores its data, and any recommendations you save, in a SQLite database (`dashboard_data.db`).

## 1. Make the database (Colab, about 5 to 10 minutes)
1. Open `Module5_Dashboard_Data.ipynb` in Colab.
2. Upload these five files without unzipping them, then wait for the uploads to finish:
   - `pklot_slot_status.csv` and `pklot_xml.zip` from `3_PKLot_Forecasting`
   - `pklot_outputs.zip` from `3_PKLot_Forecasting/Colab_Results`
   - `time_to_vacancy_outputs.zip` from `6_Time_To_Vacancy/Colab_Results`
   - `slot_recommendation_outputs.zip` from `7_Slot_Recommendation/Colab_Results`
3. Choose **Runtime → Run all**. Section 3 should end with "Passed: all 13 results are the same as in the original notebooks".
4. `dashboard_data.db` should download automatically. If it doesn't, download it from the Files panel. Put it in this folder.

## 2. Run the dashboard (your computer)
In PowerShell, in this folder:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

It opens in your browser. To stop it, press **Ctrl+C** in PowerShell.

## Files
- `app.py`: the pages
- `slot_map.py`: the clickable slot map
- `style.css` and `.streamlit/config.toml`: the look, based on a Stitch design. The fonts come from Google Fonts, so without internet the app uses standard fonts.

## Notes
- This is a **replay of recorded days**, not a live camera feed. Each prediction only uses readings up to the selected time.
- The models aren't loaded by the app. All the predictions come from `Module5_Dashboard_Data.ipynb`.
- **"Show what actually happened"** reveals later readings, so you can compare the predictions with what really happened.
- The fee rate is only an example.
- `dashboard_data.db` contains PKLot data, so `.gitignore` keeps it out of GitHub.
