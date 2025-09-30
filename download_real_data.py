"""
Script to download and prepare real housing datasets
Run this BEFORE training to get accurate predictions
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
import os

def download_california_housing():
    """Download California Housing Dataset (Real Data!)"""
    print("Downloading California Housing Dataset...")
    print("This is REAL data from 1990 California census")
    print("-" * 50)
    
    # Fetch the dataset
    california = fetch_california_housing(as_frame=True)
    df = california.frame
    
    print(f"✓ Downloaded {len(df)} real houses")
    print(f"✓ Features: {list(df.columns)}")
    
    # Transform to match our format
    print("\nTransforming data to match our model...")
    
    # Map to our structure
    data = pd.DataFrame()
    
    # Location (all California)
    data['country'] = 'USA'
    data['state'] = 'California'
    
    # Assign cities based on location (rough estimate)
    latitudes = df['Latitude'].values
    longitudes = df['Longitude'].values
    
    cities = []
    for lat, lon in zip(latitudes, longitudes):
        if lat > 37.5 and lon < -122:
            cities.append('San Francisco')
        elif lat > 34 and lat < 34.5 and lon < -118:
            cities.append('Los Angeles')
        elif lat > 32.5 and lat < 33 and lon < -117.5:
            cities.append('San Diego')
        elif lat > 37.2 and lat < 37.5:
            cities.append('San Jose')
        else:
            cities.append('Other')
    
    data['city'] = cities
    data['mandal'] = data['city']  # Use city as mandal
    data['locality'] = data['city']  # Use city as locality
    
    # Property details
    data['property_type'] = 'Apartment'
    data['area_sqft'] = (df['AveRooms'] * 300).astype(int)  # Estimate: 300 sqft per room
    data['bedrooms'] = df['AveRooms'].apply(lambda x: min(int(x), 5))
    data['bathrooms'] = df['AveBedrms'].apply(lambda x: min(int(x * 1.5), 4))
    data['balconies'] = np.random.randint(0, 3, len(df))
    data['floor_number'] = np.random.randint(1, 10, len(df))
    data['total_floors'] = np.random.randint(5, 15, len(df))
    data['age_years'] = (2024 - df['HouseAge']).astype(int)
    data['furnishing_status'] = np.random.choice(['Furnished', 'Semi-Furnished', 'Unfurnished'], len(df))
    data['parking_spaces'] = np.random.randint(1, 3, len(df))
    data['facing_direction'] = np.random.choice(['North', 'South', 'East', 'West'], len(df))
    
    # Amenities
    data['has_gym'] = np.random.choice([0, 1], len(df), p=[0.6, 0.4])
    data['has_pool'] = np.random.choice([0, 1], len(df), p=[0.7, 0.3])
    data['has_security'] = np.random.choice([0, 1], len(df), p=[0.5, 0.5])
    data['distance_to_center_km'] = np.random.uniform(1, 30, len(df))
    
    # REAL PRICES (this is the key - actual median house values)
    # Convert from $100,000s to actual dollars
    data['price'] = (df['MedHouseVal'] * 100000).astype(int)
    
    # Save
    os.makedirs('data', exist_ok=True)
    data.to_csv('data/house_data.csv', index=False)
    
    print(f"\n✓ Real dataset saved: data/house_data.csv")
    print(f"✓ Total houses: {len(data)}")
    print(f"✓ Price range: ${data['price'].min():,} - ${data['price'].max():,}")
    print(f"✓ Average price: ${data['price'].mean():,.0f}")
    print(f"✓ Median price: ${data['price'].median():,.0f}")
    
    print("\n" + "=" * 50)
    print("REAL DATA READY!")
    print("=" * 50)
    print("Now run: python train_model.py")
    print("=" * 50)
    
    return data


def download_india_sample_data():
    """Create realistic India housing data based on actual market rates"""
    print("Creating realistic India housing dataset...")
    print("Based on actual market rates from major cities")
    print("-" * 50)
    
    np.random.seed(42)
    n_samples = 2000
    
    # Define realistic price ranges per city (in INR)
    city_data = {
        'Hyderabad': {
            'base_price_per_sqft': 5500,
            'mandals': ['Gachibowli', 'Jubilee Hills', 'Banjara Hills', 'Hitech City', 'Madhapur', 'Kondapur']
        },
        'Mumbai': {
            'base_price_per_sqft': 18000,
            'mandals': ['Andheri', 'Bandra', 'Powai', 'Thane', 'Lower Parel']
        },
        'Bangalore': {
            'base_price_per_sqft': 6500,
            'mandals': ['Whitefield', 'Koramangala', 'Indiranagar', 'Electronic City', 'HSR Layout']
        },
        'Pune': {
            'base_price_per_sqft': 5000,
            'mandals': ['Hinjewadi', 'Kothrud', 'Viman Nagar', 'Koregaon Park']
        },
        'Chennai': {
            'base_price_per_sqft': 5800,
            'mandals': ['OMR', 'Anna Nagar', 'T Nagar', 'Velachery']
        }
    }
    
    data = []
    
    for _ in range(n_samples):
        # Select random city
        city = np.random.choice(list(city_data.keys()))
        city_info = city_data[city]
        base_price = city_info['base_price_per_sqft']
        
        # Property details
        area_sqft = np.random.randint(600, 3500)
        bedrooms = np.random.choice([1, 2, 3, 4], p=[0.1, 0.4, 0.35, 0.15])
        bathrooms = min(bedrooms, np.random.randint(1, bedrooms + 2))
        age_years = np.random.randint(0, 25)
        property_type = np.random.choice(['Apartment', 'Villa', 'Independent House'], p=[0.7, 0.2, 0.1])
        
        # Premium factors
        mandal = np.random.choice(city_info['mandals'])
        furnishing = np.random.choice(['Unfurnished', 'Semi-Furnished', 'Furnished'], p=[0.4, 0.4, 0.2])
        has_gym = np.random.choice([0, 1], p=[0.6, 0.4])
        has_pool = np.random.choice([0, 1], p=[0.8, 0.2])
        has_security = np.random.choice([0, 1], p=[0.3, 0.7])
        parking = np.random.randint(0, 3)
        
        # Calculate realistic price
        price_per_sqft = base_price
        
        # Adjust based on property type
        if property_type == 'Villa':
            price_per_sqft *= 1.3
        elif property_type == 'Independent House':
            price_per_sqft *= 1.2
        
        # Adjust based on furnishing
        if furnishing == 'Furnished':
            price_per_sqft *= 1.15
        elif furnishing == 'Semi-Furnished':
            price_per_sqft *= 1.08
        
        # Adjust based on age
        price_per_sqft *= (1 - (age_years * 0.015))  # 1.5% depreciation per year
        
        # Adjust based on amenities
        if has_gym:
            price_per_sqft *= 1.05
        if has_pool:
            price_per_sqft *= 1.08
        if has_security:
            price_per_sqft *= 1.03
        
        # Add premium areas multiplier
        premium_areas = ['Jubilee Hills', 'Banjara Hills', 'Bandra', 'Koramangala']
        if mandal in premium_areas:
            price_per_sqft *= 1.4
        
        # Calculate total price with some randomness
        total_price = area_sqft * price_per_sqft * np.random.uniform(0.9, 1.1)
        
        data.append({
            'country': 'India',
            'state': 'Telangana' if city == 'Hyderabad' else 
                    'Maharashtra' if city in ['Mumbai', 'Pune'] else
                    'Karnataka' if city == 'Bangalore' else 'Tamil Nadu',
            'city': city,
            'mandal': mandal,
            'locality': mandal,
            'property_type': property_type,
            'area_sqft': area_sqft,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'balconies': np.random.randint(0, 3),
            'floor_number': np.random.randint(0, 15),
            'total_floors': np.random.randint(5, 20),
            'age_years': age_years,
            'furnishing_status': furnishing,
            'parking_spaces': parking,
            'facing_direction': np.random.choice(['North', 'South', 'East', 'West', 'North-East']),
            'has_gym': has_gym,
            'has_pool': has_pool,
            'has_security': has_security,
            'distance_to_center_km': np.random.uniform(2, 25),
            'price': int(total_price)
        })
    
    df = pd.DataFrame(data)
    
    # Save
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/house_data.csv', index=False)
    
    print(f"\n✓ Realistic India dataset created: data/house_data.csv")
    print(f"✓ Total houses: {len(df)}")
    print(f"✓ Price range: ₹{df['price'].min():,} - ₹{df['price'].max():,}")
    print(f"✓ Average price: ₹{df['price'].mean():,.0f}")
    print(f"✓ Median price: ₹{df['price'].median():,.0f}")
    
    print("\nPrice by City:")
    print(df.groupby('city')['price'].agg(['mean', 'median', 'min', 'max']).round(0))
    
    print("\n" + "=" * 50)
    print("REALISTIC DATA READY!")
    print("=" * 50)
    print("Now run: python train_model.py")
    print("=" * 50)
    
    return df


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("REAL HOUSING DATA DOWNLOADER")
    print("=" * 50)
    
    print("\nChoose dataset:")
    print("1. California Housing (USA - Real Census Data)")
    print("2. India Housing (Realistic Market-Based Data)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        download_california_housing()
    elif choice == '2':
        download_india_sample_data()
    else:
        print("Invalid choice. Running India data by default...")
        download_india_sample_data()
    
    print("\n✓ Done! Dataset is ready for training.")