import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from model import AeroGravNet
from train import load_and_prep_data
import os

def analyze_and_visualize():
    print("Loading model and data for analysis...")
    
    # Load Data (Preprocessed)
    # Using the same function from train.py for consistency
    trends, sector, region, energy, numeric, y_churn, y_vol, y_seg = load_and_prep_data()
    
    # Load Model
    model = AeroGravNet(num_sectors=3, num_regions=4, num_energy=3)
    model.load_state_dict(torch.load("aerograv_model.pth"))
    model.eval()
    
    # Predict
    with torch.no_grad():
        t_trends = torch.FloatTensor(trends)
        t_sector = torch.LongTensor(sector)
        t_region = torch.LongTensor(region)
        t_energy = torch.LongTensor(energy)
        t_numeric = torch.FloatTensor(numeric)
        
        pred_churn, pred_vol, pred_seg = model(t_trends, t_sector, t_region, t_energy, t_numeric)
    
    # Convert predictions to numpy
    pred_churn = pred_churn.numpy().flatten()
    pred_vol = np.expm1(pred_vol.numpy().flatten()) # Inverse log1p
    pred_seg = torch.argmax(pred_seg, dim=1).numpy()
    
    # Load original DF for plotting context
    df = pd.read_csv("customers.csv")
    df['Pred_Churn'] = pred_churn
    df['Pred_Volume'] = pred_vol
    df['Pred_Segment'] = pred_seg
    
    label_map = {0: 'Strategic Partner', 1: 'Conservative Giant', 2: 'Aggressive Startup', 3: 'Low-Tier Research'}
    df['Pred_Segment_Label'] = df['Pred_Segment'].map(label_map)
    
    # --- Visualization 1: The Matrix (Scatter Plot) ---
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        data=df, 
        x='Tech_Adoption_Score', 
        y='Pred_Volume', 
        hue='Pred_Segment_Label',
        style='Sector',
        s=100,
        palette='viridis',
        alpha=0.7
    )
    plt.title('Aero-Grav Customer Matrix: Tech Readiness vs Predicted Volume')
    plt.axvline(x=0.6, color='gray', linestyle='--') # Theoretical division
    plt.axhline(y=500, color='gray', linestyle='--') # Theoretical division
    plt.xlabel('Tech Readiness (0-1)')
    plt.ylabel('Predicted Annual Volume (Units)')
    plt.grid(True, alpha=0.3)
    plt.savefig('matrix_plot.png')
    print("Saved matrix_plot.png")
    
    # --- Visualization 2: Buying Trends (Top 3 Potential) ---
    # Find top 3 customers with highest predicted volume growth relative to last year
    # Last year volume is approximately trends[:, -12:].sum() or just use predicted volume
    
    top_indices = np.argsort(pred_vol)[-3:]
    
    plt.figure(figsize=(14, 6))
    months = np.arange(60)
    colors = ['r', 'g', 'b']
    
    trends_original = np.load("buying_trends.npy") # Load raw trends
    
    for i, idx in enumerate(top_indices):
        cust_id = df.loc[idx, 'Customer_ID']
        trend_series = trends_original[idx].flatten()
        
        plt.plot(months, trend_series, label=f"{cust_id} (History)", color=colors[i])
        # Plot predicted mean volume as a dashed line for "next year" (conceptual)
        plt.axhline(y=pred_vol[idx]/12, ls='--', color=colors[i], alpha=0.5, label=f"{cust_id} (Pred Avg/Mo)")
        
    plt.title('Buying Trends: Top 3 High-Value Targets')
    plt.xlabel('Months (Historical)')
    plt.ylabel('Order Volume')
    plt.legend()
    plt.grid(True)
    plt.savefig('trend_forecast.png')
    print("Saved trend_forecast.png")
    
    # --- Visualization 3: Churn Risk Analysis ---
    plt.figure(figsize=(10, 6))
    churn_pivot = df.pivot_table(index='Sector', columns='Safety_Certification', values='Pred_Churn', aggfunc='mean')
    sns.heatmap(churn_pivot, annot=True, cmap='RdYlGn_r', vmin=0, vmax=1)
    plt.title('Average Churn Risk by Sector & Certification')
    plt.savefig('churn_heatmap.png')
    print("Saved churn_heatmap.png")
    
    print("\nanalysis.py complete. Visualizations generated.")

if __name__ == "__main__":
    analyze_and_visualize()
