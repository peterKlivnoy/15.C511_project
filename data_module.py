import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
import datetime

DOW_30_TICKERS = [
    'AAPL', 'AMGN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO', 'CVX', 'DIS', 
    'DOW', 'GS', 'HD', 'HON', 'IBM', 'INTC', 'JNJ', 'JPM', 'KO', 
    'MCD', 'MMM', 'MRK', 'MSFT', 'NKE', 'PG', 'TRV', 'UNH', 'V', 
    'VZ', 'WBA', 'WMT'
]

def fetch_universe_data(start_date: str, end_date: str) -> tuple:
    print(f"Downloading Dow 30 data from {start_date} to {end_date}...")
    try:
        # Removing group_by='ticker' makes extracting prices and volume much cleaner
        data = yf.download(DOW_30_TICKERS, start=start_date, end=end_date, auto_adjust=False)
        
        # Extract columns directly; if a ticker fails, it gets a NaN column which we handle later
        adj_close_df = data['Adj Close']
        volume_df = data['Volume']
    except Exception as e:
        print(f"Error fetching universe data: {e}")
        return pd.DataFrame(), pd.DataFrame()
        
    # Modern pandas syntax: use .ffill() and correctly
    adj_close_df = adj_close_df.ffill()
    volume_df = volume_df.ffill()
    
    print("Universe data successfully downloaded and cleaned.")
    return adj_close_df, volume_df

def fetch_macro_data(start_date: str, end_date: str, target_index: pd.Index = None) -> pd.DataFrame:
    print("Downloading Macro data (SPY and VIX)...")
    try:
        spy = yf.download('SPY', start=start_date, end=end_date, auto_adjust=False)
        vix = yf.download('^VIX', start=start_date, end=end_date, auto_adjust=False)
    except Exception as e:
        print(f"Error fetching macro data: {e}")
        return pd.DataFrame()
    
    macro_df = pd.DataFrame(index=spy.index)
    macro_df['SPY_High'] = spy['High']
    macro_df['SPY_Low'] = spy['Low']
    macro_df['SPY_Close'] = spy['Adj Close']
    macro_df['VIX_Close'] = vix['Adj Close']
    
    # Modern pandas syntax
    macro_df = macro_df.ffill()
    
    # CRITICAL FIX: Align the macro date index to the universe data index.
    # This prevents misaligned matrices when combining features for your ML model later.
    if target_index is not None:
        macro_df = macro_df.reindex(target_index)
        macro_df = macro_df.ffill()
        
    return macro_df

def engineer_base_signals(adj_close_df: pd.DataFrame) -> dict:
    print("Engineering base strategy signals...")
    signals = {}
    
    signals['SMA_50'] = adj_close_df.rolling(window=50).mean()
    signals['SMA_200'] = adj_close_df.rolling(window=200).mean()
    signals['SMA_20'] = adj_close_df.rolling(window=20).mean()
    signals['STD_20'] = adj_close_df.rolling(window=20).std()
    
    # CRITICAL FIX: Add 1e-8 to avoid division by zero if std dev is 0
    signals['Z_Score'] = (adj_close_df - signals['SMA_20']) / (signals['STD_20'] + 1e-8)
    
    return signals

def engineer_macro_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    print("Engineering ML macro features...")
    features = pd.DataFrame(index=macro_df.index)
    
    spy_returns = macro_df['SPY_Close'].pct_change()
    features['Market_Vol_30d'] = spy_returns.rolling(window=30).std() * np.sqrt(252)
    features['VIX'] = macro_df['VIX_Close']
    features['SPY_Ret_5d'] = macro_df['SPY_Close'].pct_change(periods=5)
    
    adx_df = ta.adx(high=macro_df['SPY_High'], low=macro_df['SPY_Low'], close=macro_df['SPY_Close'], length=14)
    
    if adx_df is not None:
        features['Market_ADX'] = adx_df['ADX_14']
    else:
        features['Market_ADX'] = np.nan
        
    return features

if __name__ == "__main__":
    end = datetime.date.today()
    start = end - datetime.timedelta(days=10*365)
    
    # 1.1 Fetch Universe
    prices, volume = fetch_universe_data(start_date=start.strftime('%Y-%m-%d'), end_date=end.strftime('%Y-%m-%d'))
    
    # 1.2 Fetch Macro (Passing prices.index to ensure dates perfectly match!)
    macro = fetch_macro_data(start_date=start.strftime('%Y-%m-%d'), end_date=end.strftime('%Y-%m-%d'), target_index=prices.index)
    
    # 1.3 Base Signals
    stock_signals = engineer_base_signals(prices)
    
    # 1.4 ML Features
    ml_features = engineer_macro_features(macro)
    
    print("\n--- Data Engineering Complete ---")
    print(f"Prices shape: {prices.shape}")
    print(f"Macro features shape: {ml_features.shape}")