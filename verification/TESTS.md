# Verification for the local build

Tested using Linux x86-64, Python 3.12, Streamlit 1.53.1 and headless Chromium 143. The Windows launcher was reviewed but not executed on a Windows host.

| Check | Result |
| --- | --- |
| Clean virtual environment, dashboard requirements only | All six unittest cases passed |
| Group 08 hourly pipeline rebuilt from saved E10 settings | Held-out MAE, RMSE and R² match the saved notebook at its displayed precision |
| Pipeline replay | All 3,488 predictions match the bundled held-out results within numerical tolerance |
| Holt-Winters verification | All six monthly estimates, both interval bounds, seasonal naïve estimates and +10% values match the notebook at its displayed precision |
| Overview in Chromium | Changed year and month, exported 720 September 2012 records, tested an impossible season selection, reset labels and totals |
| Prediction in Chromium | Pin and unpin, Clear versus Rain / snow, 24-row CSV, season and weekday updates, reset |
| Projection in Chromium | Changed scenario both ways, toggled comparison and focus, verified all six exported rows and total |
| Navigation | Switched views after reset, checked state and absence of browser page errors |

Run the tests from the dashboard directory with the environment activated.

```bash
python -m unittest discover -s tests -v
```

These tests cover the application, selected model and supplied reference outputs. They do not rerun the entire exploratory notebook or Optuna search, grade the submission or verify a hosted deployment.
