import pandas as pd
import numpy as np

def blend_allocations(cs_mom_weights: pd.DataFrame, ts_mom_weights: pd.DataFrame, 
                      mr_weights: pd.DataFrame, dynamic_allocations: pd.DataFrame,
                      rebalance_freq: str = "D") -> pd.DataFrame:
    """
    Step 4.1: Position Sizing (Updated for 3 Strategies and Frequency).
    rebalance_freq: "D" for daily ML re-allocation, "M" for monthly.
    """
    print(f"Blending 3 strategy signals with ML dynamic allocations (Freq: {rebalance_freq})...")
    
    valid_dates = dynamic_allocations.index
    
    # NEW MODULAR LOGIC: Downsample the ML Allocations if requested
    if rebalance_freq == "M":
        monthly_allocations = dynamic_allocations.resample('M').last().shift(1)
        ml_weights = monthly_allocations.reindex(valid_dates).ffill()
        ml_weights = ml_weights.bfill()
    else:
        ml_weights = dynamic_allocations.copy()
    
    cs_w = cs_mom_weights.loc[valid_dates]
    ts_w = ts_mom_weights.loc[valid_dates]
    mr_w = mr_weights.loc[valid_dates]
    
    cs_capital = ml_weights['CS_Mom_Weight'].values.reshape(-1, 1)
    ts_capital = ml_weights['TS_Mom_Weight'].values.reshape(-1, 1)
    mr_capital = ml_weights['MR_Weight'].values.reshape(-1, 1)
    
    scaled_cs = cs_w * cs_capital
    scaled_ts = ts_w * ts_capital
    scaled_mr = (mr_w * mr_capital) / 30.0
    
    return scaled_cs + scaled_ts + scaled_mr

def run_backtest(adj_close_df: pd.DataFrame, target_weights: pd.DataFrame, transaction_cost_bps: float = 5.0) -> pd.DataFrame:
    """
    Step 4.2 & 4.3: Execution Logic, Accounting & Frictions.
    Calculates actual historical performance including turnover costs.
    1 basis point (bps) = 0.01%
    """
    print(f"Running backtest engine with {transaction_cost_bps} bps friction...")
    
    prices = adj_close_df.loc[target_weights.index]
    daily_asset_returns = prices.pct_change()
    
    executable_weights = target_weights.shift(1)
    
    gross_returns = (executable_weights * daily_asset_returns).sum(axis=1)
    
    weight_changes = executable_weights.diff().abs()
    
    daily_turnover = weight_changes.sum(axis=1)
    
    tc_decimal = transaction_cost_bps / 10000.0
    transaction_costs = daily_turnover * tc_decimal
    
    net_returns = gross_returns - transaction_costs
    
    backtest_ledger = pd.DataFrame({
        'Gross_Return': gross_returns,
        'Net_Return': net_returns,
        'Turnover': daily_turnover,
        'Transaction_Costs': transaction_costs
    })
    
    backtest_ledger['Equity_Curve'] = (1 + backtest_ledger['Net_Return']).cumprod()
    
    backtest_ledger = backtest_ledger.fillna(0.0)
    backtest_ledger.iloc[0, backtest_ledger.columns.get_loc('Equity_Curve')] = 1.0 
    
    return backtest_ledger

if __name__ == "__main__":
    print("Backtest engine ready. Awaiting Phase 1-3 inputs.")