import numpy as np
import pandas as pd

class PortfolioMetrics:
    """Calculates various metrics for stock portfolios."""
    
    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate

    @staticmethod
    def calculate_daily_returns(data: pd.DataFrame) -> pd.DataFrame:
        return data.pct_change().dropna()

    @staticmethod
    def calculate_annualized_returns(daily_returns: pd.DataFrame, trading_days: int = 252) -> pd.Series:
        return daily_returns.mean() * trading_days

    @staticmethod
    def calculate_annualized_covariance(daily_returns: pd.DataFrame, trading_days: int = 252) -> pd.DataFrame:
        return daily_returns.cov() * trading_days

    @staticmethod
    def calculate_portfolio_performance(weights: np.ndarray, mean_returns: pd.Series, cov_matrix: pd.DataFrame):
        """Calculates expected return and volatility for a portfolio."""
        returns = np.sum(mean_returns * weights)
        volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return returns, volatility

    def calculate_sharpe_ratio(self, expected_return: float, volatility: float) -> float:
        """Calculates the Sharpe ratio."""
        if volatility == 0:
            return 0
        return (expected_return - self.risk_free_rate) / volatility

    @staticmethod
    def calculate_beta(stock_returns: pd.Series, market_returns: pd.Series) -> float:
        """Calculates the Beta of a stock against the market."""
        # Align dates
        aligned_data = pd.concat([stock_returns, market_returns], axis=1).dropna()
        if aligned_data.empty:
            return 1.0 # Default fallback
            
        cov = np.cov(aligned_data.iloc[:, 0], aligned_data.iloc[:, 1])[0][1]
        market_var = np.var(aligned_data.iloc[:, 1])
        if market_var == 0:
            return 1.0
        return cov / market_var
