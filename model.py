import torch
import torch.nn as nn

class AeroGravNet(nn.Module):
    def __init__(self, 
                 num_sectors=3, 
                 num_regions=4, 
                 num_energy=3, 
                 embedding_dim=8, 
                 lstm_hidden=64, 
                 lstm_layers=2):
        super(AeroGravNet, self).__init__()
        
        # --- Trend Branch (LSTM) ---
        self.lstm = nn.LSTM(input_size=1, 
                            hidden_size=lstm_hidden, 
                            num_layers=lstm_layers, 
                            batch_first=True, 
                            dropout=0.2)
        
        # --- Matrix Branch (Embeddings + Numerical) ---
        self.sector_emb = nn.Embedding(num_sectors, embedding_dim)
        self.region_emb = nn.Embedding(num_regions, embedding_dim)
        self.energy_emb = nn.Embedding(num_energy, embedding_dim)
        
        # Numerical inputs: Lift_Mass(1) + Regulatory(1) + Tech_Adoption(1) = 3
        # Total Static Features = 3 * embedding_dim + 3
        self.static_fc = nn.Sequential(
            nn.Linear(3 * embedding_dim + 3, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32)
        )
        
        # --- Fusion Layer ---
        # LSTM output (lstm_hidden) + Static features (32)
        self.fusion = nn.Sequential(
            nn.Linear(lstm_hidden + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # --- Output Heads ---
        
        # 1. Churn Risk (Binary Classification 0-1)
        self.churn_head = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 2. Next Year Volume (Regression)
        self.volume_head = nn.Sequential(
            nn.Linear(64, 1)
        )
        
        # 3. Matrix Segment (Classification 4 classes)
        self.segment_head = nn.Sequential(
            nn.Linear(64, 4) # Logits for CrossEntropy
        )
        
    def forward(self, trends, sector, region, energy, numerical_features):
        """
        trends: (Batch, 60, 1)
        sector, region, energy: (Batch) LongTensor
        numerical_features: (Batch, 3) [Lift, Reg, Tech]
        """
        
        # 1. Trend Analysis
        # LSTM output: (Batch, Seq, Hidden)
        lstm_out, _ = self.lstm(trends)
        # Take the last time step
        trend_features = lstm_out[:, -1, :] 
        
        # 2. Matrix Analysis
        e_sector = self.sector_emb(sector)
        e_region = self.region_emb(region)
        e_energy = self.energy_emb(energy)
        
        # Concatenate embeddings and numerical
        static_input = torch.cat([e_sector, e_region, e_energy, numerical_features], dim=1)
        static_features = self.static_fc(static_input)
        
        # 3. Fusion
        combined = torch.cat([trend_features, static_features], dim=1)
        fused = self.fusion(combined)
        
        # 4. Heads
        churn_risk = self.churn_head(fused)
        volume_pred = self.volume_head(fused)
        segment_logits = self.segment_head(fused)
        
        return churn_risk, volume_pred, segment_logits
