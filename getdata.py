import numpy as np
import pandas as pd
import os


def get_stock_data(file_path):
    """
    Reads stock data and returns prices and volumes.
    :param file_path: Path to the CSV file containing stock data.
    :return: Tuple of (prices, volumes).
    """
    df = pd.read_csv(file_path)

    # Ensure required columns exist
    required_columns = ["Close", "Volume"]
    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"Dataset must contain these columns: {required_columns}")

    # Convert columns to numeric and handle non-numeric issues
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")

    # Drop rows with missing or invalid data
    df = df.dropna(subset=["Close", "Volume"])

    # Sort data by Date
    if "Date" in df.columns:
        df = df.sort_values("Date")

    prices = df["Close"].tolist()
    volumes = df["Volume"].tolist()

    return prices, volumes


def get_input_data(file_path, output_file):
    """
    Processes stock data and saves it in a model-compatible format.
    :param file_path: Path to the stock data file.
    :param output_file: Path to save the processed training data.
    :return: Processed NumPy array.
    """
    prices, volumes = get_stock_data(file_path)

    # Compute features
    three_month_ma = [(i + j + k) / 3 for i, j, k in zip(volumes[:-2], volumes[1:-1], volumes[2:])]
    two_month_ma = [(i + j) / 2 for i, j in zip(volumes[:-1], volumes[1:])]
    stock_return = [(j - i) / i if i != 0 else 0 for i, j in zip(volumes[:-1], volumes[1:])]
    classification = list(map(int, [i > 0 for i in stock_return]))

    # Ensure consistent length of features
    min_length = min(len(prices), len(three_month_ma), len(two_month_ma), len(stock_return))
    prices = prices[:min_length]
    volumes = volumes[:min_length]
    three_month_ma = three_month_ma[:min_length]
    two_month_ma = two_month_ma[:min_length]
    classification = classification[:min_length]

    # Feature matrix
    input_data = np.array([
        prices,
        two_month_ma,
        three_month_ma,
        volumes,
        classification
    ]).T

    # Save to file
    np.savetxt(output_file, input_data, delimiter=",")
    return input_data


if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    # Process Apple stock data
    print("Processing Apple stock data...")
    input_file = "data/apple_stock_data.csv"
    output_file = "data/processed/apple_train_data.txt"
    get_input_data(input_file, output_file)
    print(f"Processed data saved to {output_file}")
