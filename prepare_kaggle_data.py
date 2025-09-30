"""
Convert any Kaggle housing dataset to our format
Place your downloaded CSV file in the project folder and run this script
"""

import pandas as pd
import numpy as np
import os

def clean_column_name(col):
    """Clean column names"""
    return col.lower().strip().replace(' ', '_').replace('-', '_')

def detect_and_convert_dataset(csv_path):
    """Automatically detect dataset type and convert"""
    print("=" * 60)
    print("KAGGLE DATASET CONVERTER")
    print("=" * 60)
    
    print(f"\n1. Reading file: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"   ✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    print(f"\n2. Columns found:")
    for i, col in enumerate(df.columns, 1):
        print(f"   {i}. {col}")
    
    # Clean column names
    df.columns = [clean_column_name(col) for col in df.columns]
    
    # Try to identify key columns
    print("\n3. Identifying columns...")
    
    # Find price column
    price_col = None
    for col in df.columns:
        if any(word in col for word in ['price', 'cost', 'value', 'amount', 'saleprice']):
            price_col = col
            print(f"   ✓ Price column: {price_col}")
            break
    
    if not price_col:
        print("\n   ⚠️  Could not auto-detect price column")
        print("\n   Available columns:")
        for i, col in enumerate(df.columns, 1):
            print(f"   {i}. {col}")
        choice = int(input("\n   Enter the number of the PRICE column: ")) - 1
        price_col = df.columns[choice]
    
    # Find area column
    area_col = None
    for col in df.columns:
        if any(word in col for word in ['sqft', 'area', 'size', 'square', 'sq_ft']):
            area_col = col
            print(f"   ✓ Area column: {area_col}")
            break
    
    if not area_col:
        print("\n   ⚠️  Could not auto-detect area column")
        print("\n   Available columns:")
        for i, col in enumerate(df.columns, 1):
            print(f"   {i}. {col}")
        choice = int(input("\n   Enter the number of the AREA column: ")) - 1
        area_col = df.columns[choice]
    
    # Find bedrooms
    bed_col = None
    for col in df.columns:
        if any(word in col for word in ['bed', 'bedroom', 'bhk']):
            bed_col = col
            print(f"   ✓ Bedrooms column: {bed_col}")
            break
    
    # Find bathrooms
    bath_col = None
    for col in df.columns:
        if any(word in col for word in ['bath', 'bathroom']):
            bath_col = col
            print(f"   ✓ Bathrooms column: {bath_col}")
            break
    
    # Find location columns
    city_col = None
    for col in df.columns:
        if any(word in col for word in ['city', 'location', 'locality', 'area']):
            city_col = col
            print(f"   ✓ Location column: {city_col}")
            break
    
    print("\n4. Converting to our format...")
    
    # Create new dataframe
    new_data = pd.DataFrame()
    
    # Essential columns
    new_data['price'] = df[price_col]
    new_data['area_sqft'] = df[area_col]
    
    # Bedrooms
    if bed_col:
        new_data['bedrooms'] = df[bed_col]
    else:
        new_data['bedrooms'] = np.random.randint(1, 5, len(df))
        print("   ⚠️  Bedrooms not found, using random values")
    
    # Bathrooms
    if bath_col:
        new_data['bathrooms'] = df[bath_col]
    else:
        new_data['bathrooms'] = new_data['bedrooms'].apply(lambda x: min(x, np.random.randint(1, x+2)))
        print("   ⚠️  Bathrooms not found, using estimated values")
    
    # Location
    if city_col:
        new_data['city'] = df[city_col]
        new_data['mandal'] = df[city_col]
        new_data['locality'] = df[city_col]
        
        # Try to guess country
        if 'india' in csv_path.lower() or any(city in str(df[city_col].values).lower() 
                                               for city in ['mumbai', 'delhi', 'bangalore', 'hyderabad']):
            new_data['country'] = 'India'
            new_data['state'] = 'Maharashtra'  # Default
        else:
            new_data['country'] = 'USA'
            new_data['state'] = 'California'  # Default
    else:
        new_data['country'] = 'India'
        new_data['state'] = 'Maharashtra'
        new_data['city'] = 'Mumbai'
        new_data['mandal'] = 'Central'
        new_data['locality'] = 'Downtown'
        print("   ⚠️  Location not found, using default values")
    
    # Other columns with defaults
    new_data['property_type'] = 'Apartment'
    new_data['balconies'] = np.random.randint(0, 3, len(df))
    new_data['floor_number'] = np.random.randint(1, 15, len(df))
    new_data['total_floors'] = np.random.randint(5, 20, len(df))
    new_data['age_years'] = np.random.randint(0, 20, len(df))
    new_data['furnishing_status'] = np.random.choice(['Furnished', 'Semi-Furnished', 'Unfurnished'], len(df))
    new_data['parking_spaces'] = np.random.randint(0, 3, len(df))
    new_data['facing_direction'] = np.random.choice(['North', 'South', 'East', 'West'], len(df))
    new_data['has_gym'] = np.random.choice([0, 1], len(df))
    new_data['has_pool'] = np.random.choice([0, 1], len(df))
    new_data['has_security'] = np.random.choice([0, 1], len(df))
    new_data['distance_to_center_km'] = np.random.uniform(1, 30, len(df))
    
    # Clean data
    print("\n5. Cleaning data...")
    
    # Remove rows with missing price or area
    original_len = len(new_data)
    new_data = new_data.dropna(subset=['price', 'area_sqft'])
    print(f"   ✓ Removed {original_len - len(new_data)} rows with missing values")
    
    # Remove outliers (prices too high or low)
    q1 = new_data['price'].quantile(0.01)
    q99 = new_data['price'].quantile(0.99)
    new_data = new_data[(new_data['price'] >= q1) & (new_data['price'] <= q99)]
    print(f"   ✓ Removed outliers, {len(new_data)} rows remaining")
    
    # Ensure positive values
    new_data = new_data[new_data['price'] > 0]
    new_data = new_data[new_data['area_sqft'] > 0]
    
    # Fix data types
    new_data['bedrooms'] = new_data['bedrooms'].astype(int)
    new_data['bathrooms'] = new_data['bathrooms'].astype(int)
    new_data['price'] = new_data['price'].astype(float)
    new_data['area_sqft'] = new_data['area_sqft'].astype(float)
    
    # Save
    os.makedirs('data', exist_ok=True)
    new_data.to_csv('data/house_data.csv', index=False)
    
    print("\n" + "=" * 60)
    print("✓ CONVERSION COMPLETE!")
    print("=" * 60)
    print(f"\n📊 Dataset Statistics:")
    print(f"   • Total houses: {len(new_data):,}")
    print(f"   • Price range: ${new_data['price'].min():,.0f} - ${new_data['price'].max():,.0f}")
    print(f"   • Average price: ${new_data['price'].mean():,.0f}")
    print(f"   • Median price: ${new_data['price'].median():,.0f}")
    print(f"   • Area range: {new_data['area_sqft'].min():.0f} - {new_data['area_sqft'].max():.0f} sqft")
    
    if 'city' in new_data.columns:
        print(f"\n📍 Cities in dataset:")
        print(new_data['city'].value_counts().head(10))
    
    print("\n" + "=" * 60)
    print("✅ READY TO TRAIN!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run: python train_model.py")
    print("2. Run: python app.py")
    print("3. Open: http://localhost:5000")
    print("=" * 60)
    
    return new_data


def list_csv_files():
    """List all CSV files in current directory"""
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    return csv_files


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("KAGGLE DATASET CONVERTER")
    print("=" * 60)
    
    # Find CSV files
    csv_files = list_csv_files()
    
    if not csv_files:
        print("\n❌ No CSV files found in current directory!")
        print("\nPlease:")
        print("1. Download dataset from Kaggle")
        print("2. Extract the ZIP file")
        print("3. Place the CSV file in this project folder")
        print("4. Run this script again")
        print("\nRecommended datasets:")
        print("  • India: kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india")
        print("  • USA: kaggle.com/datasets/harlfoxem/housesalesprediction")
    else:
        print(f"\n📁 Found {len(csv_files)} CSV file(s):")
        for i, file in enumerate(csv_files, 1):
            size_mb = os.path.getsize(file) / (1024 * 1024)
            print(f"   {i}. {file} ({size_mb:.2f} MB)")
        
        if len(csv_files) == 1:
            csv_path = csv_files[0]
            print(f"\n➡️  Using: {csv_path}")
        else:
            choice = int(input("\nEnter the number of the file to use: ")) - 1
            csv_path = csv_files[choice]
        
        # Convert the dataset
        try:
            detect_and_convert_dataset(csv_path)
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            print("\nIf you're having issues, please share:")
            print("1. The first few rows of your CSV")
            print("2. The column names")
            print("And I'll help you convert it manually!")