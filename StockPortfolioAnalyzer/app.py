import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from data.data_fetcher import DataFetcher
from models.portfolio_metrics import PortfolioMetrics
from models.optimizer import PortfolioOptimizer
from models.simulator import MonteCarloSimulator
from models.ml_predictor import StockPredictor
from utils.visualizer import Visualizer

# Basic Page Config
st.set_page_config(page_title="Stock Portfolio Analyzer", layout="wide", page_icon="📈")

def main():
    st.title("📈 Stock Portfolio Analyzer with Machine Learning")
    st.markdown("""
        Build, analyze, and optimize your stock portfolio using Modern Portfolio Theory (MPT) 
        and predict trends using Machine Learning.
    """)
    
    # Sidebar for inputs
    st.sidebar.header("Portfolio Parameters")
    
    tickers_input = st.sidebar.text_input("Enter Stock Tickers (comma separated)", "AAPL, MSFT, GOOGL, AMZN, TSLA")
    tickers = [t.strip().upper() for t in tickers_input.split(',') if t.strip()]
    
    start_date = st.sidebar.date_input("Start Date", datetime.now() - timedelta(days=365*3))
    end_date = st.sidebar.date_input("End Date", datetime.now())
    
    initial_investment = st.sidebar.number_input("Initial Investment ($)", min_value=1000, value=10000)
    risk_free_rate = st.sidebar.number_input("Risk-Free Rate (%)", min_value=0.0, value=2.0) / 100.0
    
    if st.sidebar.button("Analyze Portfolio"):
        if not tickers or len(tickers) < 2:
            st.warning("Please enter at least two tickers for portfolio analysis.")
            return
            
        with st.spinner("Fetching Data and Analyzing..."):
            try:
                # 1. Fetch Data
                data_fetcher = DataFetcher()
                data = data_fetcher.fetch_stock_data(tickers, str(start_date), str(end_date))
                market_data = data_fetcher.fetch_market_data(str(start_date), str(end_date))
                
                if data.empty:
                    st.error("No data fetched. Please check the tickers.")
                    return
                
                # Align columns and tickers based on available data
                available_tickers = list(data.columns)
                if len(available_tickers) < 2:
                    st.error("Not enough valid tickers found with data in the given date range. Please try others.")
                    return
                
                st.success("Data fetched successfully!")
                
                # 2. Portfolio Metrics
                metrics = PortfolioMetrics(risk_free_rate)
                daily_returns = metrics.calculate_daily_returns(data)
                mean_returns = metrics.calculate_annualized_returns(daily_returns)
                cov_matrix = metrics.calculate_annualized_covariance(daily_returns)
                
                # Calculate Betas
                betas = {}
                market_returns = market_data.pct_change().dropna()
                for t in available_tickers:
                    betas[t] = metrics.calculate_beta(daily_returns[t], market_returns)
                
                # 3. Optimization
                optimizer = PortfolioOptimizer(risk_free_rate)
                max_sharpe = optimizer.maximize_sharpe(mean_returns, cov_matrix)
                min_vol = optimizer.minimize_volatility(mean_returns, cov_matrix)
                
                ms_ret, ms_vol = metrics.calculate_portfolio_performance(max_sharpe.x, mean_returns, cov_matrix)
                mv_ret, mv_vol = metrics.calculate_portfolio_performance(min_vol.x, mean_returns, cov_matrix)
                
                ms_sharpe = metrics.calculate_sharpe_ratio(ms_ret, ms_vol)
                mv_sharpe = metrics.calculate_sharpe_ratio(mv_ret, mv_vol)
                
                # Generate Efficient Frontier
                efficient_portfolios = optimizer.calculate_efficient_frontier(mean_returns, cov_matrix)

                # Dashboard Layout
                vis = Visualizer()
                vis.set_theme()
                
                # --- Tabbed Layout ---
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "Overview", "Optimization", "Risk Analysis", 
                    "Monte Carlo", "ML Predictions"
                ])
                
                with tab1:
                    st.subheader("Historical Stock Trends")
                    st.pyplot(vis.plot_stock_trends(data))
                    
                    st.subheader("Asset Betas (vs S&P 500)")
                    beta_df = pd.DataFrame.from_dict(betas, orient='index', columns=['Beta'])
                    st.dataframe(beta_df.style.background_gradient(cmap='coolwarm'))
                    
                with tab2:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("Maximum Sharpe Portfolio")
                        st.write(f"**Expected Annual Return:** {ms_ret:.2%}")
                        st.write(f"**Annual Volatility:** {ms_vol:.2%}")
                        st.write(f"**Sharpe Ratio:** {ms_sharpe:.3f}")
                        st.pyplot(vis.plot_portfolio_pie(max_sharpe.x, available_tickers))
                        
                    with col2:
                        st.subheader("Minimum Volatility Portfolio")
                        st.write(f"**Expected Annual Return:** {mv_ret:.2%}")
                        st.write(f"**Annual Volatility:** {mv_vol:.2%}")
                        st.write(f"**Sharpe Ratio:** {mv_sharpe:.3f}")
                        st.pyplot(vis.plot_portfolio_pie(min_vol.x, available_tickers))
                        
                    st.subheader("Efficient Frontier")
                    st.pyplot(vis.plot_efficient_frontier(efficient_portfolios, ms_vol, ms_ret, mv_vol, mv_ret))
                    
                with tab3:
                    st.subheader("Correlation Matrix")
                    st.pyplot(vis.plot_correlation_matrix(daily_returns))
                    
                    st.subheader("Risk Interpretation")
                    st.markdown("""
                    - **Betas > 1** indicate the stock is more volatile than the market.
                    - **High Correlation (> 0.7)** means stocks move together, offering less diversification benefits.
                    - **Volatility** measures the standard deviation of historical returns.
                    """)
                    
                with tab4:
                    st.subheader("Monte Carlo Simulation (Maximum Sharpe Portfolio)")
                    st.write(f"Simulating next 252 trading days based on historical parameters.")
                    simulator = MonteCarloSimulator()
                    sim_paths = simulator.simulate_portfolio(max_sharpe.x, daily_returns, initial_investment)
                    
                    col1, col2, col3 = st.columns(3)
                    final_values = sim_paths[-1, :]
                    col1.metric("Expected Value (Mean)", f"${np.mean(final_values):,.2f}")
                    col2.metric("Median Value", f"${np.median(final_values):,.2f}")
                    col3.metric("5th Percentile (Worst 5%)", f"${np.percentile(final_values, 5):,.2f}")
                    
                    st.pyplot(vis.plot_monte_carlo(sim_paths))
                    
                with tab5:
                    st.subheader("1-Day Trend Prediction (Random Forest)")
                    st.markdown("""
                    Predicting whether the stock will close **Up** or **Down** tomorrow based on 
                    recent trends (Simple Moving Averages, Volatility).
                    """)
                    predictor = StockPredictor()
                    
                    pred_data = []
                    for t in available_tickers:
                        pred, acc = predictor.train_and_predict(data, t)
                        pred_data.append({"Ticker": t, "Prediction (Next Day)": pred, "Model Accuracy": f"{acc:.2%}"})
                        
                    pred_df = pd.DataFrame(pred_data)
                    st.table(pred_df)
                    st.caption("Note: Machine Learning predictions on financial data are heavily dependent on historical patterns and do not guarantee future performance.")
                    
            except Exception as e:
                st.error(f"An error occurred during analysis: {e}")

if __name__ == "__main__":
    main()
