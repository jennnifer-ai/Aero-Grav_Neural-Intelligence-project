import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from model import AeroGravNet
from data_generation import generate_customers, generate_buying_trends
import os

def load_and_prep_data():
    if not os.path.exists("customers.csv") or not os.path.exists("buying_trends.npy"):
        print("Data not found, generating...")
        df = generate_customers()
        trends = generate_buying_trends(len(df))
    else:
        df = pd.read_csv("customers.csv")
        trends = np.load("buying_trends.npy")
        
    # Encoders
    le_sector = LabelEncoder()
    le_region = LabelEncoder()
    le_energy = LabelEncoder()
    
    df['Sector_Idx'] = le_sector.fit_transform(df['Sector'])
    df['Region_Idx'] = le_region.fit_transform(df['Region'])
    df['Energy_Idx'] = le_energy.fit_transform(df['Energy_Source'])
    
    # Numerical Features
    scaler = StandardScaler()
    num_cols = ['Lift_Mass_Ratio', 'Regulatory_Speed', 'Tech_Adoption_Score']
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    numerical_data = df[num_cols].values.astype(np.float32)
    
    # Trends Normalization
    trend_scaler = StandardScaler()
    trends_reshaped = trends.reshape(-1, trends.shape[1])
    trends_norm = trend_scaler.fit_transform(trends_reshaped).reshape(trends.shape)
    
    # Targets
    y_churn = df['Churn_Risk'].values.astype(np.float32)
    y_volume = df['Est_Annual_Volume'].values.astype(np.float32) # Scale this? Maybe log
    y_segment = df['Matrix_Segment'].values.astype(np.int64)
    
    # Volume normalization for training stability
    y_volume_norm = np.log1p(y_volume)
    
    return (trends_norm, df['Sector_Idx'].values, df['Region_Idx'].values, 
            df['Energy_Idx'].values, numerical_data, y_churn, y_volume_norm, y_segment)

def train_model():
    print("Loading Data...")
    if not os.path.exists("customers.csv"):
        # Generate data if not exists (first run)
        import data_generation
        data_generation.main()
        
    trends, sector, region, energy, numeric, y_churn, y_vol, y_seg = load_and_prep_data()
    
    # Convert to Tensors
    t_trends = torch.FloatTensor(trends)
    t_sector = torch.LongTensor(sector)
    t_region = torch.LongTensor(region)
    t_energy = torch.LongTensor(energy)
    t_numeric = torch.FloatTensor(numeric)
    
    t_y_churn = torch.FloatTensor(y_churn).unsqueeze(1)
    t_y_vol = torch.FloatTensor(y_vol).unsqueeze(1)
    t_y_seg = torch.LongTensor(y_seg)
    
    # Dataset split (Simplified for this script, just fit on all for demo or split manual)
    # Ideally use DataLoader
    
    # Model Init
    model = AeroGravNet(num_sectors=3, num_regions=4, num_energy=3)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Loss Functions
    criterion_churn = nn.BCELoss()
    criterion_vol = nn.MSELoss()
    criterion_seg = nn.CrossEntropyLoss()
    
    print("Starting Training...")
    epochs = 100
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        pred_churn, pred_vol, pred_seg = model(t_trends, t_sector, t_region, t_energy, t_numeric)
        
        loss_churn = criterion_churn(pred_churn, t_y_churn)
        loss_vol = criterion_vol(pred_vol, t_y_vol)
        loss_seg = criterion_seg(pred_seg, t_y_seg)
        
        total_loss = loss_churn + loss_vol + loss_seg
        
        total_loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Loss: {total_loss.item():.4f} (Churn: {loss_churn.item():.2f}, Vol: {loss_vol.item():.2f}, Seg: {loss_seg.item():.2f})")
            
    print("Training Complete.")
    torch.save(model.state_dict(), "aerograv_model.pth")
    print("Model saved to aerograv_model.pth")

    # --- Export Data for Frontend ---
    print("Exporting data for dashboard...")
    model.eval()
    with torch.no_grad():
        p_churn, p_vol, p_seg = model(t_trends, t_sector, t_region, t_energy, t_numeric)
        
    # Get predictions
    pred_segments = torch.argmax(p_seg, dim=1).numpy()
    pred_vol = p_vol.numpy().flatten()
    pred_churn = p_churn.numpy().flatten()
    
    # Denormalize volume (inverse of log1p)
    real_vol = np.expm1(pred_vol)
    
    # Map back to original dataframe for easier export
    # We need to reconstruct the tech score (it was standardized)
    # For visualization, we'll just use the normalized tech score from inputs or original df if we had it.
    # To keep it simple, we'll reload the csv since we just saved it/loaded it.
    df_orig = pd.read_csv("customers.csv")
    
    export_data = []
    
    # Segment Colors mapping
    # 0: Strategic Partner (Green)
    # 1: Conservative Giant (Purple)
    # 2: Aggressive Startup (Blue)
    # 3: Low-Tier Research (Gray)
    colors = ['#0aff68', '#bc13fe', '#00f3ff', '#444444']
    seg_names = ['Strategic Partner', 'Conservative Giant', 'Aggressive Startup', 'Low-Tier Research']
    
    for i in range(len(df_orig)):
        row = {
            "x": float(df_orig.iloc[i]['Tech_Adoption_Score']), # Use original tech score (0-1)
            "y": float(real_vol[i]),
            "segment": seg_names[pred_segments[i]],
            "color": colors[pred_segments[i]],
            "churn_risk": float(pred_churn[i])
        }
        export_data.append(row)
        
    import json
    js_content = f"window.AERO_DATA = {json.dumps(export_data)};"
    
    with open("model_data.js", "w") as f:
        f.write(js_content)
        
    print("Data exported to model_data.js")

if __name__ == "__main__":
    # Fix import issue for data_generation main call - quick hack
    if not os.path.exists("customers.csv"):
        print("Generating Data first...")
        import data_generation # Import here to avoid circular dependency issues if any
        data_generation.main_gen() # Assuming we modify data_generation to have a distinct main function or we just replicate
        
    # Re-check existence or force generation
    if not os.path.exists("customers.csv"):
         from data_generation import generate_customers, generate_buying_trends
         df = generate_customers()
         trends = generate_buying_trends(len(df))
         df.to_csv("customers.csv", index=False)
         np.save("buying_trends.npy", trends)

    train_model()
