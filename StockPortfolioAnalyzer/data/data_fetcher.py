import yfinance as yf
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataFetcher:
    """Class to fetch financial data using yfinance."""
    
    @staticmethod
    def fetch_stock_data(tickers: list, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Fetch adjusted close prices for a list of tickers.
        """
        try:
            logger.info(f"Fetching data for {tickers} from {start_date} to {end_date}")
            data = yf.download(tickers, start=start_date, end=end_date)['Close']
            if isinstance(data, pd.Series):
                data = data.to_frame(name=tickers[0])
            data.dropna(inplace=True)
            return data
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            raise

    @staticmethod
    def fetch_market_data(start_date: str, end_date: str, ticker: str = "^GSPC") -> pd.Series:
        """
        Fetch market index data for Beta calculation. Defaults to S&P 500.
        """
        try:
            market_data = yf.download(ticker, start=start_date, end=end_date)['Close']
            market_data.dropna(inplace=True)
            return market_data
        except Exception as e:
            logger.error(f"Error fetching market data: {e}")
            raise
