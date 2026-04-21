import pandas as pd
import numpy as np

def generate_cs_momentum_signals(adj_close_df: pd.DataFrame, window: int = 126, K: int = 6) -> pd.DataFrame:
    """
    Step 2.1: Cross-Sectional Momentum (Relative Strength)
    Captures intermediate-term persistence by longing the top K winners 
    and shorting the bottom K losers based on 126-day returns.
    
    Args:
        adj_close_df: DataFrame of daily adjusted close prices.
        K: Number of stocks to long and short (default is 6 for a 30-stock Dow universe).
        
    Returns:
        pd.DataFrame of target portfolio weights (W_{i,t}).
    """
    print("Generating Cross-Sectional Momentum weights...")
    
    # 1. Core Mathematical Calculation: 126-day cumulative return
    # R_{i,t-1} = (P_{i,t-1} - P_{i,t-127}) / P_{i,t-127}
    ret_window = adj_close_df.pct_change(periods=window)
    
    # 2. Cross-Sectional Ranking
    # Rank 1 represents the highest return. We evaluate across columns (axis=1).
    ranks = ret_window.rank(axis=1, ascending=False)
    
    # Determine N (Total number of constituents available that day)
    # Using dynamic N via non-NaN count allows it to work even if universe size fluctuates
    N = ret_window.notna().sum(axis=1) 
    
    # Initialize target weights matrix with zeros
    target_weights = pd.DataFrame(0.0, index=adj_close_df.index, columns=adj_close_df.columns)
    
    # 3. Weight Allocation Logic
    # If Rank <= K: W = 1 / K (Long Winners)
    # Note: Using .values or aligning with numpy arrays handles the 2D conditionals faster
    is_long = ranks.le(K, axis=0)
    
    # If Rank > (N - K): W = -1 / K (Short Losers)
    is_short = ranks.gt(N - K, axis=0)
    
    target_weights[is_long] = 1.0 / K
    target_weights[is_short] = -1.0 / K
    
    # Clean up the 126-day initialization inherently filled with 0s
    target_weights[ret_window.isna()] = 0.0
    
    return target_weights



def generate_mean_reversion_signals(adj_close_df: pd.DataFrame, window: int = 20, z_entry: float = 2.0) -> pd.DataFrame:
    """
    Step 2.2: Short-Term Statistical Reversal (Mean Reversion)
    Acts as a liquidity provider by entering long when Z-score < -2.0, 
    and short when Z-score > 2.0. Holds until Z-score crosses zero.
    """
    print("Generating Mean Reversion weights...")
    
    # 1. Calculate Rolling Metrics (\mu and \sigma)
    mu = adj_close_df.rolling(window=window).mean()
    sigma = adj_close_df.rolling(window=window).std()
    
    # Calculate Z-Score: Z_{i,t} = (P_{i,t} - \mu_{i,t}) / \sigma_{i,t}
    # Add epsilon to prevent division by zero during flat trading periods
    z_score = (adj_close_df - mu) / (sigma + 1e-8)
    
    # 2. Initialize Target Weights Matrix
    target_weights = pd.DataFrame(np.nan, index=adj_close_df.index, columns=adj_close_df.columns)
    
    # 3. Exit Logic: Z-score crosses zero (Z_{i,t} * Z_{i,t-1} < 0)
    # np.sign() perfectly maps positive to 1, negative to -1, zero to 0.
    # If the sign changes from yesterday to today, it crossed the historic mean.
    zero_cross = np.sign(z_score) != np.sign(z_score.shift(1))
    target_weights[zero_cross] = 0.0
    
    # 4. Entry Logic
    # These override exits if a massive intra-day gap instantly triggers an opposite entry.
    # We assign capital weights of +/- 1.0 (will scale to portfolio sizing in Step 2.3)
    target_weights[z_score < -z_entry] = 1.0   # Buy the panic
    target_weights[z_score > z_entry] = -1.0  # Short the euphoria
    
    # 5. Forward-Fill (The Stateful Hold)
    # The NaN values are implicitly ignored, causing it to hold the 1.0 or -1.0 
    # until it runs into a 0.0 (the zero-cross exit).
    target_weights = target_weights.ffill()
    
    # Clean up initialization phase
    target_weights = target_weights.fillna(0.0)
    
    return target_weights


def generate_ts_momentum_signals(adj_close_df: pd.DataFrame, fast_window: int = 50, slow_window: int = 200) -> pd.DataFrame:
    """Absolute Time-Series Momentum (Trend Following)"""
    fast_sma = adj_close_df.rolling(window=fast_window).mean()
    slow_sma = adj_close_df.rolling(window=slow_window).mean()
    
    target_weights = pd.DataFrame(0.0, index=adj_close_df.index, columns=adj_close_df.columns)
    
    # Buy if short-term trend is higher than long-term trend
    target_weights[fast_sma > slow_sma] = 1.0 / 30.0 # Equal weight the longs
    # Go to cash (0.0) or short (-1.0/30) when trend breaks
    target_weights[fast_sma < slow_sma] = 0.0 
    
    return target_weights


def calculate_strategy_returns(adj_close_df: pd.DataFrame, mom_weights: pd.DataFrame, mr_weights: pd.DataFrame, ts_mom_weights: pd.DataFrame = None) -> pd.DataFrame:
    """
    Step 2.3: Strategy Forward Returns
    Calculates the combined theoretical daily returns for both strategies,
    rigorously enforcing a 1-day lag to prevent look-ahead bias.
    """
    print("Calculating strategy forward returns...")
    
    # Calculate simple Close-to-Close returns
    asset_returns = adj_close_df.pct_change()
    
    # ** THE MOST CRITICAL STEP IN QUANTITATIVE BACKTESTING **
    # Shift weights by 1 day! A signal generated at 4:00 PM Tuesday 
    # cannot start capturing returns until Wednesday.
    exec_cs_mom = mom_weights.shift(1)
    exec_mr = mr_weights.shift(1)
    
    # Calculate raw captured returns per asset
    captured_mom = exec_cs_mom * asset_returns
    captured_mr = exec_mr * asset_returns
    
    # Aggregate Portfolio Sizing:
    # Momentum is already sized to W=1/K natively in Step 2.1. We just sum the returns.
    port_cs_mom = captured_mom.sum(axis=1)
    
    # Mean Reversion triggers weight=1 for each asset. To keep leverage sane, 
    # we assume equal capital split across the N=30 universe size.
    port_mr = captured_mr.sum(axis=1) / 30.0 
    
    # Safely handle the new 3rd strategy
    results = {'CS_Momentum': port_cs_mom, 'Mean_Reversion': port_mr}
    
    if ts_mom_weights is not None:
        exec_ts = ts_mom_weights.shift(1)
        port_ts = (exec_ts * asset_returns).sum(axis=1)
        results['TS_Momentum'] = port_ts
        
    return pd.DataFrame(results).fillna(0.0)









