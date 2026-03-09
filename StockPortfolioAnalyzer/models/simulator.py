import numpy as np
import pandas as pd

class MonteCarloSimulator:
    """Performs Monte Carlo simulations for portfolio future returns."""
    
    def __init__(self, num_simulations: int = 1000, time_horizon: int = 252):
        self.num_simulations = num_simulations
        self.time_horizon = time_horizon
        
    def simulate_portfolio(self, weights: np.ndarray, daily_returns: pd.DataFrame, initial_investment: float = 10000.0) -> np.ndarray:
        """
        Simulate portfolio values over a time horizon.
        """
        portfolio_returns = daily_returns.dot(weights)
        
        mu = portfolio_returns.mean()
        sigma = portfolio_returns.std()
        
        simulated_paths = np.zeros((self.time_horizon, self.num_simulations))
        simulated_paths[0] = initial_investment
        
        shocks = np.random.normal(mu, sigma, (self.time_horizon, self.num_simulations))
        
        for t in range(1, self.time_horizon):
            simulated_paths[t] = simulated_paths[t-1] * (1 + shocks[t])
            
        return simulated_paths
