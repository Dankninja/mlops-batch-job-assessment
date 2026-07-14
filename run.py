import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MLOps-style batch job for generating trading signals."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config file"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output JSON file"
    )

    parser.add_argument(
        "--log-file",
        required=True,
        help="Path to log file"
    )

    return parser.parse_args()


def setup_logging(log_file):
    """Configure file and console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def load_config(config_path):
    """Load and validate the YAML configuration."""
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML configuration: {exc}"
        ) from exc

    if not isinstance(config, dict):
        raise ValueError(
            "Invalid config structure: expected a YAML mapping."
        )

    required_fields = [
        "seed",
        "window",
        "version"
    ]

    missing_fields = [
        field
        for field in required_fields
        if field not in config
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required config fields: {missing_fields}"
        )

    if not isinstance(config["seed"], int):
        raise ValueError(
            "Config field 'seed' must be an integer."
        )

    if (
        not isinstance(config["window"], int)
        or config["window"] <= 0
    ):
        raise ValueError(
            "Config field 'window' must be a positive integer."
        )

    if not isinstance(config["version"], str):
        raise ValueError(
            "Config field 'version' must be a string."
        )

    return config


def load_dataset(input_path):
    """Load and validate the input CSV dataset."""
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    try:
        # The provided CSV has each complete row wrapped in quotes.
        # QUOTE_NONE makes pandas treat the internal commas as delimiters.
        df = pd.read_csv(
            path,
            quoting=3
        )

    except pd.errors.EmptyDataError as exc:
        raise ValueError(
            "Input CSV is empty."
        ) from exc

    except pd.errors.ParserError as exc:
        raise ValueError(
            f"Invalid CSV format: {exc}"
        ) from exc

    # Remove surrounding quote characters left by quoting=3.
    df.columns = df.columns.str.strip('"')

    df = df.map(
        lambda value: value.strip('"')
        if isinstance(value, str)
        else value
    )

    if df.empty:
        raise ValueError(
            "Input CSV is empty."
        )

    if "close" not in df.columns:
        raise ValueError(
            "Required column 'close' is missing."
        )

    try:
        df["close"] = pd.to_numeric(
            df["close"],
            errors="raise"
        )

    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Column 'close' must contain numeric values."
        ) from exc

    return df


def generate_signal(df, window):
    """
    Compute the rolling mean and generate the binary signal.

    The first window - 1 rows have NaN rolling means.
    Comparisons against NaN evaluate to False, so these
    rows consistently receive signal 0.
    """
    logging.info(
        "Computing rolling mean with window=%d",
        window
    )

    rolling_mean = (
        df["close"]
        .rolling(window=window)
        .mean()
    )

    logging.info(
        "Generating binary signal"
    )

    signal = (
        df["close"] > rolling_mean
    ).astype(int)

    return signal


def write_json(output_path, data):
    """Write a dictionary to a JSON file."""
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=2
        )


def main():
    """Run the batch-processing job."""
    args = parse_arguments()

    try:
        setup_logging(
            args.log_file
        )

    except Exception as exc:
        print(
            f"Failed to initialize logging: {exc}",
            file=sys.stderr
        )
        return 1

    start_time = time.perf_counter()

    # Used if config loading fails before version is available.
    version = "unknown"

    logging.info(
        "Job started"
    )

    try:
        # ---------------------------------
        # 1. Load and validate configuration
        # ---------------------------------

        config = load_config(
            args.config
        )

        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set deterministic seed.
        np.random.seed(seed)

        logging.info(
            "Config loaded and validated: "
            "seed=%d, window=%d, version=%s",
            seed,
            window,
            version,
        )

        # -----------------------------
        # 2. Load and validate dataset
        # -----------------------------

        df = load_dataset(
            args.input
        )

        logging.info(
            "Rows loaded: %d",
            len(df)
        )

        # -----------------------------
        # 3. Rolling mean
        # 4. Generate signal
        # -----------------------------

        signal = generate_signal(
            df,
            window
        )

        # -----------------------------
        # 5. Metrics and timing
        # -----------------------------

        latency_ms = round(
            (
                time.perf_counter()
                - start_time
            )
            * 1000
        )

        metrics = {
            "version": version,
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": round(
                float(signal.mean()),
                4
            ),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        # Write success metrics.
        write_json(
            args.output,
            metrics
        )

        logging.info(
            "Metrics summary: "
            "rows_processed=%d, "
            "signal_rate=%.4f, "
            "latency_ms=%d",
            metrics["rows_processed"],
            metrics["value"],
            metrics["latency_ms"],
        )

        logging.info(
            "Job ended with status=success"
        )

        # Print final metrics JSON to stdout.
        print(
            json.dumps(
                metrics,
                indent=2
            )
        )

        return 0

    except Exception as exc:
        logging.exception(
            "Job failed: %s",
            exc
        )

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }

        # metrics.json must be written
        # even when the job fails.
        try:
            write_json(
                args.output,
                error_metrics
            )

        except Exception as write_error:
            logging.error(
                "Could not write error metrics: %s",
                write_error
            )

        logging.info(
            "Job ended with status=error"
        )

        return 1


if __name__ == "__main__":
    sys.exit(
        main()
    )