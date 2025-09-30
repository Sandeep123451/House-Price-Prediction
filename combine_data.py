import pandas as pd
import os

def clean_column_name(col):
    """Cleans a column name by making it lowercase and replacing spaces with underscores."""
    return col.lower().strip().replace(' ', '_')

def combine_indian_city_data():
    """
    Combines housing data from multiple Indian city CSV files into one master file.
    """
    print("=" * 50)
    print("🚀 Starting: Combine Indian City Housing Data")
    print("=" * 50)

    # List of your 6 city CSV files
    city_files = [
        'Bangalore.csv', 'Chennai.csv', 'Delhi.csv',
        'Hyderabad.csv', 'Kolkata.csv', 'Mumbai.csv'
    ]

    all_dataframes = []
    
    for filename in city_files:
        if os.path.exists(filename):
            print(f"✅ Reading '{filename}'...")
            try:
                # Read the CSV file into a DataFrame
                df = pd.read_csv(filename)
                
                # Clean all column names
                df.columns = [clean_column_name(col) for col in df.columns]
                
                all_dataframes.append(df)
            except Exception as e:
                print(f"   - ❌ Error reading {filename}: {e}")
        else:
            print(f"   - ⚠️  Warning: File not found - '{filename}'")

    if not all_dataframes:
        print("\n❌ No data files were found or read. Please check your file names.")
        return

    print("\n🔗 Combining all data files into one...")
    master_df = pd.concat(all_dataframes, ignore_index=True)

    output_filename = 'india_master_data.csv'
    print(f"\n💾 Saving combined data to '{output_filename}'...")
    master_df.to_csv(output_filename, index=False)

    print("\n" + "=" * 50)
    print("🎉 SUCCESS! Master data file created.")
    print("=" * 50)
    print(f"📊 Final Dataset Shape: {master_df.shape[0]} rows, {master_df.shape[1]} columns.")
    print(f"✨ Columns are: {list(master_df.columns)}")
    print("\n➡️  Next Step: We will now adapt the training script.")

if __name__ == '__main__':
    combine_indian_city_data()