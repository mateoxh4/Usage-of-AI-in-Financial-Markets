import yfinance as yf
import os

# Fetch Apple stock data for the last 5 years
data = yf.download("AAPL", period="5y")

# Ensure the "data" directory exists
os.makedirs("data", exist_ok=True)

data.reset_index(inplace=True)

# Save the data to a CSV file
data.to_csv("data/apple_stock_data.csv", index=False)

print("Apple stock data has been saved to data/apple_stock_data.csv")
