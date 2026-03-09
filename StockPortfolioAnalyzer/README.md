# Stock Portfolio Analyzer with Machine Learning

A production-quality Python application that provides portfolio analytics, optimization using Modern Portfolio Theory, Monte Carlo simulations, and Machine Learning predictors to evaluate and guide investment strategies. 

## Features
- **Data Fetching:** Real-time stock data retrieval utilizing `yfinance`.
- **Metrics Calculation:** Automated computation of standard metrics (Expected Return, Volatility, Sharpe Ratio, Beta against S&P 500).
- **Portfolio Optimization:** Identifies the Maximum Sharpe Ratio and Minimum Volatility portfolios while plotting the Efficient Frontier.
- **Monte Carlo Simulation:** Forecast future portfolio values over a 1-year time horizon using hundreds of simulated paths.
- **Machine Learning Predictor:** Forecasts short-term stock movements using a Scikit-Learn Random Forest Classifier.
- **Interactive Dashboard:** Beautiful and highly interactive User Interface built with Streamlit.

## Technology Stack
- **Dashboard:** Streamlit
- **Data Handling:** Pandas, NumPy
- **Machine Learning & Optimization:** Scikit-learn, SciPy
- **Data Acquisition:** yfinance
- **Visuals:** Matplotlib, Seaborn

## Setup

1. **Clone/Navigate to Project:**
   ```bash
   cd StockPortfolioAnalyzer
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Application:**
   ```bash
   streamlit run app.py
   ```
