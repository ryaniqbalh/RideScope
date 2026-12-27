# RideScope · Group 08

**CSC4600 Data Mining**  
Understanding and Predicting Bike Sharing Demand · Capital Bikeshare, Washington, DC

A Streamlit application for operators comparing hourly rental demand and planners exploring six-month demand scenarios.

| Access | Location |
| --- | --- |
| Local demo | [Open RideScope after starting the server](http://localhost:8501) |
| Hosted Streamlit app | Pending deployment by Group 08. Add the verified URL before submission. |
| Group repository | Add the Group 08 GitHub URL if using a repository. This package is the ZIP version. |
| Data | [UCI Bike Sharing](https://doi.org/10.24432/C5W894) · raw hourly data and prepared dashboard files included |

## Quick start

Extract the entire ZIP into a short writable path. Use 64-bit Python 3.12. Internet access is required to install packages the first time. The dashboard reads its data, graphics and model locally. It needs no API keys, data uploads, Colab connection or model training for the demo.

**Windows** — double-click `START_WINDOWS.bat` next to this README. The launcher creates a separate environment in the dashboard directory, installs the pinned requirements on first use and starts Streamlit on localhost. Keep the terminal open. If the browser does not open, use the local demo link above. Ctrl+C stops the server.

**Manual Windows setup** — run from the directory containing this README. These commands also work in PowerShell without changing its execution policy.

```powershell
cd dashboard
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost --server.port 8501
```

**macOS or Linux**

```bash
cd dashboard
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address localhost --server.port 8501
```

Open [localhost on port 8501](http://localhost:8501) in the same computer's browser. If another app uses this port, replace 8501 with 8502 in the command and URL. Reuse the same environment for future runs. Do not run the notebook to start the app.

## Demo checks

| View | Test interaction | Check on screen |
| --- | --- | --- |
| Overview | Reset, then choose 2012 and September | 3,292,679 total rentals before filtering. September 2012 shows 218,573 across 720 recorded hours. |
| Overview | Add Winter to that selection, then reset | Clear empty state, then all four filter labels and all counts return to their original values. |
| Prediction | Reset. Pin the default 08:00 profile, then change only Weather to Rain / snow. | 648 rentals under Clear and 543 under Rain / snow. The pinned profile remains visible. |
| Prediction | Change Hour of day | Both estimates refer to the new hour. Open the model section for test metrics, group errors and the notebook SHAP plot. |
| Projection | Switch Baseline to +10% demand | January–June 2013 rises from 1,020,525 to 1,122,578. The range changes, historical values stay fixed. |
| Projection | Enable Compare seasonal naïve and Focus on 2013 | View both methods over the forecast period and the last six historical months. Inspect the validation table below. |

Each view includes a CSV download. The history download is under *Data coverage and downloads*. The exported prediction file includes all 24 sets of model inputs, the selected hour and the pinned case if present. Forecast exports retain decimals. The group report requires screenshots of all three working views. The PNGs in `screenshots/` are captures from this build, including two additional comparison states.

## Technical map

| File | Purpose |
| --- | --- |
| `dashboard/app.py` | Streamlit controls, per-view state, model calls, validation displays and downloads |
| `dashboard/ui.py`, `dashboard/plots.py` | Presentation components, labels and interactive Plotly charts |
| `dashboard/demand.py` | Data loading, filters, hourly feature rows, scenario bounds and error metrics |
| `dashboard/pipeline.py` | Importable form of the group's Step 1 sensor cleaner and feature transformer |
| `dashboard/assets/` | Local UI illustration, icon, styles and the SHAP image from the supplied notebook |
| `dashboard/data/hour.csv` | Original UCI hourly file, 17,379 rows and 17 columns |
| `dashboard/data/e10.joblib` | Trained scikit-learn pipeline, including preprocessing |
| `dashboard/data/test_predictions.csv` | Predictions for the chronological test set, joined to hour.csv by instant |
| `dashboard/data/forecast.csv` | Six full-precision forecasts for both methods, baseline interval and +10% case |
| `dashboard/data/validation.csv` | Observed counts and predictions for the last six months of 2012 |
| `dashboard/tests/test_dashboard.py` | Automated model, data, navigation and control checks |
| `notebook/` | Original Group 08 notebook with saved outputs, unchanged. Keep private. |

### How the notebook connects

- **History** uses the 2011–2012 hourly records. Filters affect only Overview. The 165 absent hourly slots are not treated as zero. Filtered calendar months can be partial. A bar replaces the trend line for a single month or separated months to avoid drawing over missing selections.
- **Season labels** follow the current [UCI variable table](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) and the last notebook evaluation. They are 1 Winter, 2 Spring, 3 Summer, 4 Autumn. The old archive readme and earlier notebook labels differ. The app preserves the numerical codes and uses the hourly UCI formula for the Celsius display. The uploaded notebook itself has not been rewritten.
- **Prediction** uses the saved Optuna E10 settings and random seed 42. The fitted pipeline was rebuilt from the source data because the uploaded notebook did not include a trained model file. The first 80% of unique dates end on 6 August 2012. The remaining 3,488 hours form the test set. The model receives only the 12 raw predictors specified by the group. Negative outputs are clipped to zero.
- The selected hour comes from 24 model predictions with the other inputs held fixed. The initial inputs reproduce the numerical settings of the group's Step 4 widget, including season code 2, June, Wednesday, year code 1, normalized temperature 0.55, linked feels-like index, humidity 60% and wind index 0.18. Calendar choices are hypothetical. There is no current weather feed. Counts are network rentals per hour, not distinct bicycles, station inventories or fleet requirements.
- **Projection** uses the Step 3 monthly aggregation and the six-month July–December 2012 validation window. The final additive Holt-Winters fit uses 24 months. The approximate range is the fitted value plus or minus 1.96 times the sample standard deviation of the fitted residuals times the square root of the month ahead, with a floor of zero. This range is heuristic. The +10% scenario scales the estimate and both bounds by 1.10. The seasonal naïve reference is unchanged. Totals are calculated before rounding.
- The model is evaluated against the group's own targets on the original split. The display separates five-fold CV from held-out test results. Both hourly targets remain unmet. The validation MAPE target is met. Changing a control never changes a model performance score.

## Tests and optional rebuild

In `dashboard/`, use the same Python environment as the app. For example, on Windows run `.venv\Scripts\python.exe -m unittest discover -s tests -v`. On macOS or Linux run `.venv/bin/python -m unittest discover -s tests -v`. The tests include rescoring all 3,488 held-out rows and checking all six forecast rows against the rounded Colab output.

Rebuilding is unnecessary for deployment. Work on a copy when regenerating artifacts. Run `python rebuild_model.py` with the pinned environment to refit E10 without repeating the hyperparameter search. It verifies the notebook test metrics before replacing the model. Only use trusted, locally generated joblib files.

To regenerate the monthly data, install `statsmodels==0.14.6` in that environment and run `python rebuild_forecast.py`. Numerical optimization can differ between processors and BLAS builds. The verified export used Linux x86-64, Python 3.12, the pinned packages and OpenBLAS with the Haswell kernel and one thread. On compatible hardware the corresponding shell command is `OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 python rebuild_forecast.py`. The script preserves the reference CSVs if the fit fails to converge or rounded outputs differ. Restart Streamlit after replacing any files.

For full experiments see the original notebook. In Google Colab, supply the bundled `hour.csv` when prompted. Its own interface uses ipywidgets. The Streamlit entry point is separate.

## Streamlit deployment

1. With team approval, use a dedicated repository containing the **contents** of `dashboard/` at its root. Include the hidden `.streamlit/config.toml`, source, data, model, assets and requirements. Exclude the virtual environment, student details and private notebook. Keep the submission ZIP separate.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), choose the authorized repository, branch and `app.py`. Select Python 3.12. No secrets are needed.
3. Test access from another browser using the intended audience's permissions. Add the verified hosted app URL and repository link to the access table. A localhost link works only on the machine running the server.

## Credits and references

- Fanaee-T, H. (2013). [Bike Sharing](https://doi.org/10.24432/C5W894) [Dataset]. UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip). The raw hourly file is unchanged. Aggregation, model outputs and UI labels are derived for this dashboard.
- Fanaee-T, H., & Gama, J. (2013). [Event labeling combining ensemble detectors and background knowledge](https://doi.org/10.1007/s13748-013-0040-3). Progress in Artificial Intelligence.
- Group 08. CSC4600 Bike Sharing Project (Updated), Week 6 proposal slide 4 and draft report §5. These supply the analytical methods, model settings, reference metrics, SHAP figure and wireframe.
- Runtime libraries and documentation — [Streamlit](https://docs.streamlit.io/), [Plotly](https://plotly.com/python/), [pandas](https://pandas.pydata.org/docs/), [NumPy](https://numpy.org/doc/), [scikit-learn](https://scikit-learn.org/stable/), [SciPy](https://docs.scipy.org/doc/scipy/), [joblib](https://joblib.readthedocs.io/). [Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
- Forecast and notebook tools — [statsmodels](https://www.statsmodels.org/stable/), [Optuna](https://optuna.org/), [SHAP](https://shap.readthedocs.io/), [Matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/), [ipywidgets](https://ipywidgets.readthedocs.io/), [IPython](https://ipython.org/). UI icons include Streamlit's built-in Material symbols and original SVGs.

The Streamlit implementation and testing used OpenAI ChatGPT / Codex assistance. The team should review the implementation, reproduce the checks and disclose tool use under the lecturer's instructions.
