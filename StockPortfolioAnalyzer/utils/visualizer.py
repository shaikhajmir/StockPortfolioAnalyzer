import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

class Visualizer:
    """Creates visualizations for the portfolio analyzer."""
    
    @staticmethod
    def set_theme():
        sns.set_theme(style="darkgrid")
        
    @staticmethod
    def plot_stock_trends(data: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(10, 5))
        for col in data.columns:
            ax.plot(data.index, data[col] / data[col].iloc[0] * 100, label=col)
        ax.set_title("Normalized Stock Trends (Base 100)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Normalized Price")
        ax.legend()
        return fig

    @staticmethod
    def plot_efficient_frontier(efficient_portfolios: list, max_sharpe_vol, max_sharpe_ret, min_vol_vol, min_vol_ret):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        vols = [p[1] for p in efficient_portfolios]
        rets = [p[0] for p in efficient_portfolios]
        
        ax.plot(vols, rets, 'b--', label='Efficient Frontier')
        ax.scatter(max_sharpe_vol, max_sharpe_ret, marker='*', color='r', s=200, label='Maximum Sharpe Portfolio')
        ax.scatter(min_vol_vol, min_vol_ret, marker='*', color='g', s=200, label='Minimum Volatility Portfolio')
        
        ax.set_title("Efficient Frontier")
        ax.set_xlabel("Volatility (Risk)")
        ax.set_ylabel("Expected Return")
        ax.legend()
        return fig
        
    @staticmethod
    def plot_monte_carlo(simulated_paths: np.ndarray):
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot only first 100 simulations to avoid clutter
        ax.plot(simulated_paths[:, :100], alpha=0.1, color='blue')
        
        # Plot mean and median paths
        ax.plot(np.mean(simulated_paths, axis=1), color='red', linewidth=2, label='Mean Path')
        ax.plot(np.median(simulated_paths, axis=1), color='green', linewidth=2, label='Median Path')
        
        ax.set_title("Monte Carlo Portfolio Simulation (1 Year)")
        ax.set_xlabel("Days")
        ax.set_ylabel("Portfolio Value")
        ax.legend()
        return fig

    @staticmethod
    def plot_correlation_matrix(daily_returns: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(daily_returns.corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        ax.set_title("Asset Returns Correlation Matrix")
        return fig
    
    @staticmethod
    def plot_portfolio_pie(weights: np.ndarray, tickers: list):
        fig, ax = plt.subplots(figsize=(8, 8))
        mask = weights > 0.01
        filtered_weights = weights[mask]
        filtered_tickers = [tickers[i] for i in range(len(tickers)) if mask[i]]
        
        ax.pie(filtered_weights, labels=filtered_tickers, autopct='%1.1f%%', startangle=90)
        ax.set_title("Portfolio Allocation")
        return fig
