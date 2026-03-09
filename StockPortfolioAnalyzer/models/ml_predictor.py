import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import logging

logger = logging.getLogger(__name__)

class StockPredictor:
    """Machine Learning model to predict if stock trend will be positive or negative."""
    
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def prepare_data(self, df: pd.DataFrame, ticker: str):
        """Prepare features and target for a specific stock."""
        data = pd.DataFrame(df[ticker])
        data.columns = ['Close']
        data['Returns'] = data['Close'].pct_change()
        data['SMA_10'] = data['Close'].rolling(window=10).mean()
        data['SMA_50'] = data['Close'].rolling(window=50).mean()
        data['Volatility'] = data['Returns'].rolling(window=20).std()
        
        # Target: 1 if next day return is > 0, else 0
        data['Target'] = (data['Returns'].shift(-1) > 0).astype(int)
        
        features_cols = ['Returns', 'SMA_10', 'SMA_50', 'Volatility']
        # The last row has features but NaN target. We need it for prediction.
        if len(data) > 0:
            latest_features = data[features_cols].iloc[-1:]
        else:
            latest_features = pd.DataFrame()
            
        data.dropna(inplace=True)
        return data, latest_features
        
    def train_and_predict(self, data: pd.DataFrame, ticker: str):
        """Trains model and evaluates accuracy, returns prediction for next day."""
        try:
            prepared_data, latest_features = self.prepare_data(data, ticker)
            
            features = ['Returns', 'SMA_10', 'SMA_50', 'Volatility']
            if prepared_data.empty or latest_features.empty:
                return "Insufficient Data", 0.0
                
            X = prepared_data[features]
            y = prepared_data['Target']
            
            if len(X) < 100:
                return "Insufficient Data", 0.0
                
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
            
            self.model.fit(X_train, y_train)
            
            test_preds = self.model.predict(X_test)
            acc = accuracy_score(y_test, test_preds)
            
            # Predict next day
            # If the latest feature has NaN (e.g. not enough data points for SMA_50)
            if latest_features.isnull().values.any():
                return "Not Enough History", 0.0
                
            next_day_pred = self.model.predict(latest_features)[0]
            sentiment = "Up" if next_day_pred == 1 else "Down"
            
            return sentiment, acc
        except Exception as e:
            logger.error(f"Error in ML Predictor: {e}")
            return "Error", 0.0
