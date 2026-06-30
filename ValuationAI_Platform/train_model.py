import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("🤖 TRAINING AI VALUATION MODEL")
print("="*60)

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Generate dataset
print("\n📊 Generating dataset (1970-2050)...")

np.random.seed(42)
n_samples = 10000

data = {
    'area': np.random.randint(800, 8000, n_samples),
    'bedrooms': np.random.randint(1, 8, n_samples),
    'bathrooms': np.random.choice([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5], n_samples),
    'stories': np.random.randint(1, 6, n_samples),
    'mainroad': np.random.choice(['yes', 'no'], n_samples),
    'guestroom': np.random.choice(['yes', 'no'], n_samples),
    'basement': np.random.choice(['yes', 'no'], n_samples),
    'hotwaterheating': np.random.choice(['yes', 'no'], n_samples),
    'airconditioning': np.random.choice(['yes', 'no'], n_samples),
    'parking': np.random.randint(0, 5, n_samples),
    'prefarea': np.random.choice(['yes', 'no'], n_samples),
    'furnishingstatus': np.random.choice(['furnished', 'semi-furnished', 'unfurnished'], n_samples),
    'house_age': np.random.uniform(0, 80, n_samples),
    'year_built': np.random.randint(1970, 2051, n_samples),
    'purchase_month': np.random.randint(1, 13, n_samples),
    'crime_rate': np.random.uniform(0, 100, n_samples),
    'school_rating': np.random.uniform(1, 10, n_samples),
    'transit_score': np.random.uniform(0, 100, n_samples),
    'walkability_score': np.random.uniform(0, 100, n_samples),
    'green_space': np.random.choice(['yes', 'no'], n_samples),
    'view_type': np.random.choice(['none', 'garden', 'city', 'ocean', 'mountain'], n_samples),
}

df = pd.DataFrame(data)

# Derived features
df['total_rooms'] = df['bedrooms'] + df['bathrooms']
df['area_stories'] = df['area'] * df['stories']
df['bed_bath_ratio'] = df['bedrooms'] / df['bathrooms'].replace(0, 0.5)
df['is_summer'] = df['purchase_month'].isin([5,6,7,8]).astype(int)

# Luxury score
df['luxury_score'] = (
    (df['airconditioning'] == 'yes').astype(int) * 0.25 +
    (df['hotwaterheating'] == 'yes').astype(int) * 0.15 +
    (df['prefarea'] == 'yes').astype(int) * 0.25 +
    df['parking'] * 0.15 +
    (df['green_space'] == 'yes').astype(int) * 0.10 +
    (df['view_type'] != 'none').astype(int) * 0.10
) * df['area'] / 1000

# Location score
df['location_score'] = (
    df['school_rating'] * 5 +
    df['transit_score'] * 0.3 +
    df['walkability_score'] * 0.3 -
    df['crime_rate'] * 0.5
)

# Neighborhood
neighborhoods = ['A', 'B', 'C', 'D', 'E']
neighborhood_multipliers = {'A': 1.5, 'B': 1.2, 'C': 1.0, 'D': 0.8, 'E': 0.6}
df['neighborhood'] = np.random.choice(neighborhoods, n_samples, p=[0.15, 0.25, 0.30, 0.20, 0.10])
df['neighborhood_multiplier'] = df['neighborhood'].map(neighborhood_multipliers)

# Market trend
df['market_trend'] = 1 + (df['year_built'] - 1970) / 100

# View multiplier
view_multipliers = {'none': 1.0, 'garden': 1.1, 'city': 1.2, 'ocean': 1.5, 'mountain': 1.3}
df['view_multiplier'] = df['view_type'].map(view_multipliers)

# Future bonus
df['future_bonus'] = np.where(df['year_built'] > 2025, (df['year_built'] - 2025) * 30000, 0)

# Calculate price
base_price = 50000
df['price'] = (
    base_price + df['area'] * 300 + df['bedrooms'] * 50000 + df['bathrooms'] * 35000 +
    df['stories'] * 45000 + df['house_age'] * -2000 +
    (df['mainroad'] == 'yes').astype(int) * 80000 +
    (df['guestroom'] == 'yes').astype(int) * 50000 +
    (df['basement'] == 'yes').astype(int) * 40000 +
    (df['hotwaterheating'] == 'yes').astype(int) * 30000 +
    (df['airconditioning'] == 'yes').astype(int) * 100000 +
    df['parking'] * 35000 + (df['prefarea'] == 'yes').astype(int) * 150000 +
    df['neighborhood_multiplier'] * 200000 + df['luxury_score'] * 6000 +
    df['location_score'] * 2000 + df['view_multiplier'] * 100000 +
    df['future_bonus'] + (df['green_space'] == 'yes').astype(int) * 50000 +
    np.random.normal(0, 50000, n_samples)
)

df['price'] = df['price'].clip(lower=50000)
df['price_per_area'] = df['price'] / df['area']

# Convert categorical
categorical_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                   'airconditioning', 'prefarea', 'green_space', 'view_type']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].str.capitalize()

df['furnishingstatus'] = df['furnishingstatus'].str.capitalize()

# Save dataset
df.to_csv('data/housing_dataset.csv', index=False)
print(f"✅ Dataset saved: {len(df)} rows, {len(df.columns)} columns")
print(f"✅ Year range: 1970-2050")

# Prepare for training
print("\n🔧 Preparing features...")
X = df.drop('price', axis=1)
y = df['price']

# Remove derived columns
for col in ['future_bonus', 'view_multiplier']:
    if col in X.columns:
        X = X.drop(col, axis=1)

# Encode categorical
categorical_cols = X.select_dtypes(include=['object']).columns
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
numerical_cols = X.select_dtypes(include=[np.number]).columns
X_train_scaled = scaler.fit_transform(X_train[numerical_cols])
X_test_scaled = scaler.transform(X_test[numerical_cols])

print(f"✅ Training set: {len(X_train)} samples")
print(f"✅ Test set: {len(X_test)} samples")

# Train model
print("\n🎯 Training Gradient Boosting model...")
model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n📊 Model Performance:")
print(f"   R² Score: {r2:.4f}")
print(f"   RMSE: ${rmse:,.2f}")

# Save models
print("\n💾 Saving models...")
joblib.dump(model, 'models/house_price_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(label_encoders, 'models/label_encoders.pkl')
joblib.dump(numerical_cols.tolist(), 'models/numerical_columns.pkl')

# Save metrics
metrics_df = pd.DataFrame([{
    'model': 'Gradient Boosting',
    'r2_score': r2,
    'rmse': rmse,
    'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
}])
metrics_df.to_csv('models/model_metrics.csv', index=False)

print("✅ Models saved to 'models/' directory")
print("\n" + "="*60)
print("🎉 TRAINING COMPLETE!")
print("="*60)
print("\n📁 Files created:")
print("   • data/housing_dataset.csv")
print("   • models/house_price_model.pkl")
print("   • models/scaler.pkl")
print("   • models/label_encoders.pkl")
print("   • models/numerical_columns.pkl")
print("   • models/model_metrics.csv")
print("\n🚀 You can now run: python app.py")
print("="*60)
