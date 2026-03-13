import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler
from utils.logger import get_logger
import warnings
warnings.filterwarnings('ignore')

logger = get_logger(__name__)


class TemporalFusionTransformer(nn.Module):
    def __init__(self, n_features: int, n_historical: int = 72, n_future: int = 24,
                 n_heads: int = 4, n_layers: int = 3, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        
        self.n_features = n_features
        self.n_historical = n_historical
        self.n_future = n_future
        
        self.input_embedding = nn.Linear(n_features, d_model)
        
        self.static_covariate_embedding = nn.Linear(n_features, d_model)
        
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=n_layers)
        
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=n_layers)
        
        self.temporal_variable_selection = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(n_features)
        ])
        
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LeakyReLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )
        
        self.fusion = nn.Linear(d_model * 3, d_model)
        
        self.quantile_output = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LeakyReLU(),
            nn.Linear(d_model // 2, 3)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x_historical, x_future, static_features=None):
        batch_size = x_historical.shape[0]
        
        embedded = self.input_embedding(x_historical)
        
        for i in range(self.n_features):
            if i < embedded.shape[2]:
                selected = self.temporal_variable_selection[i](embedded[:, :, i])
                embedded[:, :, i] = selected
        
        encoded = self.transformer_encoder(embedded)
        
        if static_features is not None:
            static = self.static_covariate_embedding(static_features)
            static = static.unsqueeze(1).expand(-1, self.n_historical, -1)
            encoded = encoded + static
        
        future_embedded = self.input_embedding(x_future)
        
        decoded = self.transformer_decoder(future_embedded, encoded)
        
        for i in range(decoded.shape[2]):
            gate_input = torch.cat([decoded[:, :, i], encoded[:, :, i]], dim=-1)
            gate = self.gate(gate_input)
            decoded[:, :, i] = decoded[:, :, i] * gate + encoded[:, :, i] * (1 - gate)
        
        fused = torch.cat([encoded[:, -1:, :], decoded[:, 0:1, :], decoded.mean(dim=1, keepdim=True)], dim=-1)
        fused = self.fusion(fused)
        
        quantiles = self.quantile_output(fused)
        
        return quantiles.squeeze(1)


class TFTPredictor:
    def __init__(self, n_features: int, n_historical: int = 72, n_future: int = 24):
        self.n_features = n_features
        self.n_historical = n_historical
        self.n_future = n_future
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = TemporalFusionTransformer(
            n_features=n_features,
            n_historical=n_historical,
            n_future=n_future,
            n_heads=4,
            n_layers=3,
            d_model=128,
            dropout=0.1
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scaler = StandardScaler()
        
        self.trained = False
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'close') -> Tuple[np.ndarray, np.ndarray]:
        feature_cols = [c for c in df.columns if c not in ['time', target_col]]
        
        X = df[feature_cols].fillna(0).values
        y = df[target_col].values
        
        X_scaled = self.scaler.fit_transform(X)
        
        X_hist = []
        X_future = []
        y_future = []
        
        for i in range(self.n_historical + self.n_future, len(X_scaled)):
            hist = X_scaled[i - self.n_historical - self.n_future:i - self.n_future]
            future = X_scaled[i - self.n_future:i]
            target = y[i - self.n_future:i]
            
            X_hist.append(hist)
            X_future.append(future)
            y_future.append(target)
        
        return np.array(X_hist), np.array(X_future), np.array(y_future)
    
    def train(self, df: pd.DataFrame, epochs: int = 100, batch_size: int = 32, 
              target_col: str = 'close') -> dict:
        logger.info(f"Training TFT model with {epochs} epochs...")
        
        X_hist, X_future, y_future = self.prepare_data(df, target_col)
        
        X_hist_tensor = torch.FloatTensor(X_hist).to(self.device)
        X_future_tensor = torch.FloatTensor(X_future).to(self.device)
        
        y_min = y_future.min()
        y_max = y_future.max()
        y_normalized = (y_future - y_min) / (y_max - y_min + 1e-8)
        y_tensor = torch.FloatTensor(y_normalized).to(self.device)
        
        dataset = TensorDataset(X_hist_tensor, X_future_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        losses = []
        
        self.model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            for batch_hist, batch_future, batch_y in dataloader:
                self.optimizer.zero_grad()
                
                quantiles = self.model(batch_hist, batch_future)
                
                q_loss = self.quantile_loss(batch_y, quantiles)
                
                loss = q_loss
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}/{epochs}, Loss: {avg_loss:.6f}")
        
        self.trained = True
        
        return {'losses': losses, 'final_loss': losses[-1]}
    
    def quantile_loss(self, y_true, quantiles):
        q = torch.tensor([0.1, 0.5, 0.9]).to(self.device)
        
        losses = []
        
        for i, qi in enumerate(q):
            errors = y_true - quantiles[:, i]
            loss = torch.max(qi * errors, (qi - 1) * errors)
            losses.append(loss.mean())
        
        return sum(losses) / len(losses)
    
    def predict(self, X_hist: np.ndarray, X_future: np.ndarray) -> dict:
        if not self.trained:
            logger.warning("Model not trained, returning baseline predictions")
            return {'p10': np.zeros(len(X_hist)), 'p50': np.zeros(len(X_hist)), 'p90': np.zeros(len(X_hist))}
        
        self.model.eval()
        
        with torch.no_grad():
            X_hist_tensor = torch.FloatTensor(X_hist).to(self.device)
            X_future_tensor = torch.FloatTensor(X_future).to(self.device)
            
            quantiles = self.model(X_hist_tensor, X_future_tensor)
            
            p10 = quantiles[:, 0].cpu().numpy()
            p50 = quantiles[:, 1].cpu().numpy()
            p90 = quantiles[:, 2].cpu().numpy()
        
        return {'p10': p10, 'p50': p50, 'p90': p90}
    
    def predict_next(self, df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
        if not self.trained:
            logger.warning("Model not trained")
            return pd.DataFrame()
        
        feature_cols = [c for c in df.columns if c not in ['time', 'close']]
        
        X = df[feature_cols].fillna(0).values
        X_scaled = self.scaler.transform(X)
        
        last_hist = X_scaled[-self.n_historical:]
        
        predictions = []
        
        for h in range(horizon):
            hist_input = last_hist[-self.n_historical:].reshape(1, self.n_historical, -1)
            future_input = X_scaled[-self.n_future:].reshape(1, self.n_future, -1)
            
            result = self.predict(hist_input, future_input)
            
            predictions.append({
                'horizon': h + 1,
                'p10': result['p10'][0],
                'p50': result['p50'][0],
                'p90': result['p90'][0]
            })
        
        return pd.DataFrame(predictions)
    
    def save(self, filepath: str):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler': self.scaler,
            'n_features': self.n_features,
            'n_historical': self.n_historical,
            'n_future': self.n_future,
            'trained': self.trained
        }, filepath)
        logger.info(f"TFT model saved to {filepath}")
    
    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scaler = checkpoint['scaler']
        self.n_features = checkpoint['n_features']
        self.n_historical = checkpoint['n_historical']
        self.n_future = checkpoint['n_future']
        self.trained = checkpoint['trained']
        
        logger.info(f"TFT model loaded from {filepath}")


tft_predictor = None

def create_tft_model(n_features: int, historical: int = 72, future: int = 24) -> TFTPredictor:
    global tft_predictor
    tft_predictor = TFTPredictor(n_features, historical, future)
    return tft_predictor
