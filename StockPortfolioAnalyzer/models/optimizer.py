import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .portfolio_metrics import PortfolioMetrics

class PortfolioOptimizer:
    """Optimizes portfolios based on Modern Portfolio Theory (MPT)."""
    
    def __init__(self, risk_free_rate: float = 0.02):
        self.metrics = PortfolioMetrics(risk_free_rate)
        
    def maximize_sharpe(self, mean_returns: pd.Series, cov_matrix: pd.DataFrame):
        num_assets = len(mean_returns)
        args = (mean_returns, cov_matrix)
        
        # We want to minimize negative sharpe
        def negative_sharpe(weights, mean_returns, cov_matrix):
            p_ret, p_vol = self.metrics.calculate_portfolio_performance(weights, mean_returns, cov_matrix)
            return -self.metrics.calculate_sharpe_ratio(p_ret, p_vol)
            
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_guess = num_assets * [1. / num_assets,]
        
        result = minimize(negative_sharpe, initial_guess, args=args,
                        method='SLSQP', bounds=bounds, constraints=constraints)
                        
        return result
        
    def minimize_volatility(self, mean_returns: pd.Series, cov_matrix: pd.DataFrame):
        num_assets = len(mean_returns)
        args = (mean_returns, cov_matrix)
        
        def portfolio_volatility(weights, mean_returns, cov_matrix):
            return self.metrics.calculate_portfolio_performance(weights, mean_returns, cov_matrix)[1]
            
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_guess = num_assets * [1. / num_assets,]
        
        result = minimize(portfolio_volatility, initial_guess, args=args,
                        method='SLSQP', bounds=bounds, constraints=constraints)
                        
        return result
        
    def calculate_efficient_frontier(self, mean_returns: pd.Series, cov_matrix: pd.DataFrame, num_points: int = 50):
        """Generates points for the Efficient Frontier."""
        max_sharpe_res = self.maximize_sharpe(mean_returns, cov_matrix)
        min_vol_res = self.minimize_volatility(mean_returns, cov_matrix)
        
        target_returns = np.linspace(
            self.metrics.calculate_portfolio_performance(min_vol_res.x, mean_returns, cov_matrix)[0],
            self.metrics.calculate_portfolio_performance(max_sharpe_res.x, mean_returns, cov_matrix)[0],
            num_points
        )
        
        efficient_portfolios = []
        num_assets = len(mean_returns)
        args = (mean_returns, cov_matrix)
        
        def portfolio_volatility(weights, mean_returns, cov_matrix):
            return self.metrics.calculate_portfolio_performance(weights, mean_returns, cov_matrix)[1]
            
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_guess = num_assets * [1. / num_assets,]
        
        for target in target_returns:
            constraints = (
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x: self.metrics.calculate_portfolio_performance(x, mean_returns, cov_matrix)[0] - target}
            )
            result = minimize(portfolio_volatility, initial_guess, args=args,
                            method='SLSQP', bounds=bounds, constraints=constraints)
            efficient_portfolios.append((target, result.fun, result.x))
            
        return efficient_portfolios
