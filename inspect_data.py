import pandas as pd

# This option ensures we can see all columns without them being hidden
pd.set_option('display.max_columns', None)

try:
    df = pd.read_csv('india_master_data.csv')

    print("--- First 5 Rows of Your Data ---")
    print(df.head())

    print("\n\n--- Summary of Your Columns and Data Types ---")
    df.info()

except FileNotFoundError:
    print("Error: 'india_master_data.csv' not found. Make sure it's in the same folder.")