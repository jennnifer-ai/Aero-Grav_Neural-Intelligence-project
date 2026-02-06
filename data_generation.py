import pandas as pd
import numpy as np
import random

def generate_customers(n=500, random_seed=42):
    """
    Generates synthetic customer data for the Antigravity market.
    """
    np.random.seed(random_seed)
    random.seed(random_seed)

    sectors = ['Government', 'Private', 'Research']
    energy_sources = ['Zero-point', 'Electrogravitic', 'Fusion-Hybrid']
    regions = ['EU-Grav', 'FAA-Space', 'Pan-Asian', 'Off-World']

    data = {
        'Customer_ID': [f'CUST_{i:04d}' for i in range(n)],
        'Sector': np.random.choice(sectors, n, p=[0.2, 0.5, 0.3]),
        'Region': np.random.choice(regions, n),
        'Energy_Source': np.random.choice(energy_sources, n, p=[0.1, 0.6, 0.3]),
        'Lift_Mass_Ratio': np.random.uniform(1.2, 5.0, n), # 1.0 is neutral buoyancy
        'Regulatory_Speed': np.random.randint(1, 24, n), # Months to approve
        'Safety_Certification': np.random.choice(['Grade-A', 'Grade-B', 'Grade-C', 'Experimental'], n),
        'Tech_Adoption_Score': np.random.uniform(0, 1, n), # 0 = Laggard, 1 = Innovator
        'Est_Annual_Volume': np.random.randint(10, 1000, n) # Initial estimate, will be refined
    }
    
    # Add some correlation: Government tends to be slower
    df = pd.DataFrame(data)
    
    # Adjust Regularory Speed based on Sector
    df.loc[df['Sector'] == 'Government', 'Regulatory_Speed'] += 12
    
    # Assign Matrix Quadrants (Target Variable 1)
    # High Value (Vol > 500) & High Tech (> 0.6) -> Strategic Partner
    # High Value (Vol > 500) & Low Tech (< 0.6) -> Conservative Giant
    # Low Value (Vol < 500) & High Tech (> 0.6) -> Aggressive Startup
    # Low Value (Vol < 500) & Low Tech (< 0.6) -> Low-Tier Research
    
    def get_quadrant(row):
        high_val = row['Est_Annual_Volume'] > 500
        high_tech = row['Tech_Adoption_Score'] > 0.6
        
        if high_val and high_tech: return 0 # Strategic Partner
        if high_val and not high_tech: return 1 # Conservative Giant
        if not high_val and high_tech: return 2 # Aggressive Startup
        return 3 # Low-Tier Research

    df['Matrix_Segment'] = df.apply(get_quadrant, axis=1)
    df['Churn_Risk'] = np.random.uniform(0, 1, n) # Target Variable 2: Churn Probability
    
    # Correlation: Low Tech + Low Speed = Higher Churn Risk
    mask_high_risk = (df['Tech_Adoption_Score'] < 0.4) & (df['Regulatory_Speed'] > 18)
    df.loc[mask_high_risk, 'Churn_Risk'] += 0.3
    df['Churn_Risk'] = df['Churn_Risk'].clip(0, 1)

    return df

def generate_buying_trends(n_customers, months=60, random_seed=42):
    """
    Generates time-series buying data (LSTM Input).
    Returns shape: (n_customers, months, 1)
    """
    np.random.seed(random_seed)
    
    # Base trends
    trends = np.zeros((n_customers, months))
    
    for i in range(n_customers):
        # Random starting point
        base = np.random.uniform(10, 50)
        
        # Trend component: Linear growth or decline
        slope = np.random.uniform(-0.5, 1.0)
        trend_line = base + slope * np.arange(months)
        
        # Seasonality: 12-month cycle
        seasonality = np.sin(np.arange(months) * (2 * np.pi / 12)) * np.random.uniform(2, 10)
        
        # Noise
        noise = np.random.normal(0, 2, months)
        
        # Shocks: Sudden grant or breakthrough (random spikes)
        shocks = np.zeros(months)
        if np.random.random() > 0.7:
            spike_month = np.random.randint(10, 50)
            shocks[spike_month:spike_month+3] += np.random.uniform(20, 50) # Big order spike
            
        series = trend_line + seasonality + noise + shocks
        series = np.maximum(series, 0) # No negative orders
        
        trends[i] = series
        
    return trends[..., np.newaxis] # Expand dims for LSTM (Batch, Time, Features)

if __name__ == "__main__":
    print("Generating synthetic data...")
    df = generate_customers()
    trends = generate_buying_trends(len(df))
    
    print(f"Customer Data Shape: {df.shape}")
    print(f"Buying Trends Shape: {trends.shape}")
    
    df.to_csv("customers.csv", index=False)
    np.save("buying_trends.npy", trends)
    print("Data saved to customers.csv and buying_trends.npy")
