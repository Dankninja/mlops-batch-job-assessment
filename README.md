# MLOps Batch Job Technical Assessment

A minimal MLOps-style Python batch job that processes OHLCV market data, computes a rolling mean on the `close` column, generates a binary trading signal, and produces structured metrics and detailed logs.

## Project Structure

```text
.
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json
└── run.log
```

## Configuration

The application loads its configuration from `config.yaml`.

```yaml
seed: 42
window: 5
version: "v1"
```

- `seed`: Random seed used for reproducibility.
- `window`: Rolling mean window size.
- `version`: Version included in the output metrics.

## Processing Logic

The program:

1. Loads and validates the YAML configuration.
2. Sets the configured NumPy random seed.
3. Loads and validates the input CSV dataset.
4. Verifies that the required `close` column exists.
5. Computes a rolling mean of `close` using the configured window.
6. Generates a binary signal:
   - `1` when `close > rolling_mean`
   - `0` otherwise
7. Computes the signal rate and execution latency.
8. Writes structured metrics to `metrics.json`.
9. Writes detailed execution logs to `run.log`.

### Initial Rolling Window Handling

For the first `window - 1` rows, a complete rolling window is not available, so the rolling mean is `NaN`.

Comparisons of `close > NaN` evaluate to `False`. Therefore, these rows consistently receive a signal value of `0`.

## Local Setup

Python 3.9 or later is recommended.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Local Run

Run the application with:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

A successful run prints the final metrics JSON to standard output and creates:

- `metrics.json`
- `run.log`

## Example Successful Output

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 37,
  "seed": 42,
  "status": "success"
}
```

`latency_ms` depends on the execution environment and may vary between runs.

## Docker

Build the Docker image:

```bash
docker build -t mlops-task .
```

Run the container:

```bash
docker run --rm mlops-task
```

The container runs the batch job and prints the final metrics JSON to standard output.

## Error Handling

The application handles validation and processing failures including:

- Missing input file
- Missing configuration file
- Invalid YAML configuration
- Missing required configuration fields
- Invalid configuration values
- Invalid CSV format
- Empty dataset
- Missing required `close` column
- Non-numeric values in the `close` column

On failure:

- The error is written to the log.
- The output metrics file is written with `status: "error"`.
- The application exits with a non-zero status code.

## Reproducibility

The configured NumPy random seed is set before processing. Given the same input data and configuration, the signal computation and signal rate are deterministic.

Execution latency is observational and may vary between environments.