# Isolation Forest Monitor

A compact Python utility that trains an Isolation Forest on baseline sensor readings and then flags anomalies in subsequent observations. It is designed for operations teams that need a repeatable, low-token workflow to triage drifting IoT or application metrics without calling external LLMs.

> Built with OpenClaw for karthik765.

## Features

- Uses scikit-learn's Isolation Forest for unsupervised anomaly detection
- Chronological split: first portion becomes the baseline, the rest is continuously monitored
- CLI-friendly arguments for contamination level, baseline split ratio, and CSV export
- Includes a synthetic sample dataset to validate the workflow end-to-end

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python monitor.py data/sample_readings.csv --baseline-ratio 0.7 --contamination 0.05 --export anomalies.csv
```

Output shows each detected anomaly plus the path to the exported CSV (if requested).

## CSV Format

Input CSV files must include:

| column     | description                               |
|------------|-------------------------------------------|
| timestamp  | ISO 8601 timestamp (chronological order)   |
| reading    | Numeric metric to monitor for anomalies    |

See `data/sample_readings.csv` for a concrete reference.

## Implementation Notes

- Isolation Forest uses 150 estimators and fixes the random seed for reproducibility.
- The script sorts data chronologically to tolerate out-of-order rows.
- Scores and boolean anomaly flags are appended to the dataframe before optional export; the CLI only prints concise, human-ready alerts.

## License

MIT
