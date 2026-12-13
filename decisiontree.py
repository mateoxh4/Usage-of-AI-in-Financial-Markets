import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from datetime import datetime, timedelta

# Function to plot a graph for stock data
def plot_stock_data(dates, actual_prices, predicted_prices=None, title="Stock Prices"):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, actual_prices, label="Actual Prices", marker="o")
    if predicted_prices is not None:
        plt.plot(dates, predicted_prices, label="Predicted Prices", linestyle="--")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.show()

# Function to predict future prices using Decision Tree Regressor
def predict_with_decision_tree(data_file, prediction_period=180):
    """
    Predict future stock prices using Decision Tree Regressor.
    :param data_file: Path to the stock data CSV file.
    :param prediction_period: Number of days to predict into the future.
    """
    # Read and preprocess data
    df = pd.read_csv(data_file)

    df.columns = df.columns.str.strip()  # Strip extra spaces
    if "Date" not in df.columns:
        raise KeyError("The dataset does not contain a 'Date' column. Check the file.")


    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Close"])

    # Prepare data for regression
    df["Days"] = (df["Date"] - df["Date"].min()).dt.days
    df["3_Month_MA"] = df["Close"].rolling(window=180).mean()
    df["Daily_Return"] = df["Close"].pct_change()
    df = df.dropna()


    x = df[["Days", "3_Month_MA", "Daily_Return"]]
    y = df["Close"]

    # Split data into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    # Train the Decision Tree Regressor
    model = DecisionTreeRegressor(random_state=42)
    model.fit(x_train, y_train)

    # Evaluate the model
    print(f"Model R^2 Score on Test Data: {model.score(x_test, y_test):.4f}")

    # Generate predictions for the historical data
    df["Predicted"] = model.predict(x)

    # Plot actual vs predicted prices for historical data
    plot_stock_data(df["Date"], df["Close"], df["Predicted"], title="Actual vs Predicted Stock Prices (Historical)")

    # Forecast future prices
    last_date = df["Date"].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, prediction_period + 1)]
    future_features = pd.DataFrame({
        "Days": [(date - df["Date"].min()).days for date in future_dates],
        "3_Month_MA": [df["3_Month_MA"].iloc[-1]] * prediction_period,  # Use the last known MA
        "Daily_Return": [df["Daily_Return"].iloc[-1]] * prediction_period  # Use the last known return
    })
    future_prices = model.predict(future_features)

    # Plot future predictions
    plot_stock_data(
        future_dates,
        future_prices,
        title=f"Stock Price Prediction for the Next {prediction_period} Days (Decision Tree)"
    )

    return future_dates, future_prices

if __name__ == "__main__":
    # Path to the stock data CSV file
    input_file = "data/apple_stock_data.csv"
    prediction_period = 180  # Predict for the next 6 months

    # Predict and visualize stock prices
    print("Predicting stock prices using Decision Tree...")
    future_dates, future_prices = predict_with_decision_tree(input_file, prediction_period=prediction_period)


