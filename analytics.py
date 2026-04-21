import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates

def calculate_performance_metrics(daily_returns: pd.Series, risk_free_rate: float = 0.0) -> dict:
    """
    Step 5.1: Risk & Return Metrics
    Calculates CAGR, Annualized Volatility, Sharpe Ratio, and Max Drawdown 
    for a given series of daily net returns.
    """
    # 1. CAGR (Compound Annual Growth Rate)
    cumulative_return = (1 + daily_returns).prod()
    trading_days = len(daily_returns)
    cagr = (cumulative_return ** (252 / trading_days)) - 1
    
    # 2. Annualized Volatility
    ann_volatility = daily_returns.std() * np.sqrt(252)
    
    # 3. Sharpe Ratio (assuming 0% risk-free rate for simplicity, adjustable via arg)
    daily_rf = risk_free_rate / 252
    excess_returns = daily_returns - daily_rf
    # Add epsilon to prevent division by zero
    sharpe_ratio = (excess_returns.mean() / (excess_returns.std() + 1e-8)) * np.sqrt(252)
    
    # 4. Maximum Drawdown
    cumulative_equity = (1 + daily_returns).cumprod()
    rolling_peak = cumulative_equity.cummax()
    drawdown = (cumulative_equity - rolling_peak) / rolling_peak
    max_drawdown = drawdown.min()
    
    return {
        "CAGR": cagr,
        "Ann_Volatility": ann_volatility,
        "Sharpe_Ratio": sharpe_ratio,
        "Max_Drawdown": max_drawdown
    }

def calculate_trade_analysis(daily_returns: pd.Series) -> dict:
    """
    Step 5.2: Trade Analysis
    Calculates the Daily Win Rate and Profit Factor. 
    (Note: Since this is a continuous portfolio, we proxy 'trades' as daily PnL).
    """
    # Filter out days where returns were exactly 0 (e.g., holding 100% cash)
    active_days = daily_returns[daily_returns != 0.0]
    
    winning_days = active_days[active_days > 0]
    losing_days = active_days[active_days < 0]
    
    # Win Rate
    win_rate = len(winning_days) / len(active_days) if len(active_days) > 0 else 0.0
    
    # Profit Factor (Gross Profits / Absolute Gross Losses)
    gross_profit = winning_days.sum()
    gross_loss = np.abs(losing_days.sum())
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else np.nan
    
    return {
        "Win_Rate": win_rate,
        "Profit_Factor": profit_factor
    }

def plot_backtest_results(equity_curves: pd.DataFrame):
    """
    Step 5.3: Visualization
    Plots the Cumulative Equity Curve comparing strategies, and an Underwater Plot 
    for the ML Ensemble drawdowns. 
    Assumes equity_curves has columns like ['Momentum', 'Mean_Reversion', 'ML_Ensemble']
    """
    import matplotlib.style as style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [3, 1]})
    
    # --- Top Plot: Cumulative Equity Curve ---
    plot_colors = {
        'CS_Momentum': '#1f77b4',
        'TS_Momentum': '#ff7f0e',
        'Mean_Reversion': '#2ca02c',
        'ML_Ensemble': '#d62728'
    }
    
    for col in equity_curves.columns:
        # Assuming starting equity is 1.0
        color = plot_colors.get(col, None)
        linewidth = 2.5 if col == 'ML_Ensemble' else 1.5
        ax1.plot(equity_curves.index, equity_curves[col], label=col, linewidth=linewidth, color=color)
        
    ax1.set_title("OOS Strategy Performance: Cumulative Equity vs Baselines", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Portfolio Value (Base 1.0)", fontsize=12)
    ax1.legend(loc="upper left")
    
    # --- Bottom Plot: Underwater Plot (Drawdowns) ---
    # We will plot the drawdown for the primary ML Ensemble strategy
    if 'ML_Ensemble' in equity_curves.columns:
        target_curve = equity_curves['ML_Ensemble']
    else:
        target_curve = equity_curves.iloc[:, -1] # Default to the last column
        
    rolling_peak = target_curve.cummax()
    drawdown = (target_curve - rolling_peak) / rolling_peak
    
    ax2.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
    ax2.plot(drawdown.index, drawdown, color='red', linewidth=1)
    ax2.set_title("Underwater Plot (Drawdowns)", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Drawdown %", fontsize=12)
    
    # Format Y axis as percentages
    vals = ax2.get_yticks()
    ax2.set_yticklabels(['{:,.1%}'.format(x) for x in vals])
    
    plt.tight_layout()
    plt.show()

def generate_icm_report(backtest_returns_df: pd.DataFrame):
    """
    Utility function to print a clean text report for your ICM.
    Pass a dataframe where columns are your different strategies.
    """
    print("\n" + "="*50)
    print(" INVESTMENT COMMITTEE MEMORANDUM METRICS")
    print("="*50)
    
    for strategy_name in backtest_returns_df.columns:
        strat_returns = backtest_returns_df[strategy_name]
        
        perf = calculate_performance_metrics(strat_returns)
        trades = calculate_trade_analysis(strat_returns)
        
        print(f"\n--- {strategy_name} ---")
        print(f"CAGR:              {perf['CAGR']:.2%}")
        print(f"Ann Volatility:    {perf['Ann_Volatility']:.2%}")
        print(f"Sharpe Ratio:      {perf['Sharpe_Ratio']:.2f}")
        print(f"Max Drawdown:      {perf['Max_Drawdown']:.2%}")
        print(f"Daily Win Rate:    {trades['Win_Rate']:.2%}")
        print(f"Profit Factor:     {trades['Profit_Factor']:.2f}")
    
    print("\n" + "="*50)

def plot_macro_regimes(macro_df: pd.DataFrame):
    """
    Phase 1.1: Plots SPY vs VIX to visualize market regimes.
    Assumes macro_df has 'SPY' and 'VIX' columns.
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    color = 'tab:blue'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('SPY Price', color=color)
    ax1.plot(macro_df.index, macro_df['SPY_Close'], color=color, linewidth=1.5)
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('VIX', color=color)
    ax2.plot(macro_df.index, macro_df['VIX_Close'], color=color, alpha=0.5, linewidth=1)
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Highlight high volatility periods (VIX > 30)
    high_vol = macro_df['VIX_Close'] > 30
    ax2.fill_between(macro_df.index, 0, 100, where=high_vol, color='red', alpha=0.1, transform=ax1.get_xaxis_transform())
    
    plt.title('Market Regimes: SPY Price vs VIX')
    plt.grid(False) # Turn off grid to avoid mess with twin axes
    plt.show()

def plot_feature_correlation(features_df: pd.DataFrame):
    """
    Phase 1.2: Heatmap to check for multicollinearity among ML features.
    """
    plt.figure(figsize=(10, 8))
    corr = features_df.corr()
    
    # Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', 
                vmax=1, vmin=-1, center=0, square=True, linewidths=.5)
    plt.title('ML Feature Correlation Heatmap')
    plt.show()

def plot_rolling_sharpe(returns_df: pd.DataFrame, window: int = 126):
    """
    Phase 2.1: Plots the 6-month (126 trading days) rolling Sharpe ratio.
    """
    plt.figure(figsize=(12, 6))
    
    for col in returns_df.columns:
        rolling_mean = returns_df[col].rolling(window).mean()
        rolling_std = returns_df[col].rolling(window).std()
        # Annualized rolling Sharpe
        rolling_sharpe = (rolling_mean / (rolling_std + 1e-8)) * np.sqrt(252)
        plt.plot(rolling_sharpe.index, rolling_sharpe, label=col, alpha=0.8, linewidth=1.5)
        
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.title(f'{window}-Day Rolling Annualized Sharpe Ratio')
    plt.ylabel('Sharpe Ratio')
    plt.legend()
    plt.show()

def plot_base_equity_curves(base_returns_df: pd.DataFrame):
    """
    Phase 2.1b: Plots the continuous 10-year equity growth of just the base strategies.
    Assumes base_returns_df contains daily returns for the full 10-year dataset.
    """
    equity_curves = (1 + base_returns_df).cumprod()
    
    plt.figure(figsize=(12, 6))
    
    plot_colors = {
        'CS_Momentum': '#1f77b4',
        'TS_Momentum': '#ff7f0e',
        'Mean_Reversion': '#2ca02c'
    }
    
    for col in equity_curves.columns:
        color = plot_colors.get(col, None)
        plt.plot(equity_curves.index, equity_curves[col], label=col, color=color, linewidth=1.5)
        
    plt.title('10-Year Historical Equity Curves: Base Strategies (No ML Ensemble)')
    plt.ylabel('Cumulative Portfolio Value (Base=1.0)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_feature_importance(model, feature_names: list):
    """
    Phase 3.1: RF Feature Importance. Pass the trained Random Forest model and column names.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)
    
    plt.figure(figsize=(10, 6))
    plt.title('Random Forest Feature Importances')
    plt.barh(range(len(indices)), importances[indices], color='b', align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.show()

def plot_allocation_rotation(allocations_df: pd.DataFrame):
    """
    Phase 3.2: 100% Stacked Area Chart of Strategy Allocations over time.
    """
    plt.figure(figsize=(12, 6))
    
    # Ensure it sums to 1 in case of rounding errors
    allocs = allocations_df.div(allocations_df.sum(axis=1), axis=0)
    
    plt.stackplot(allocs.index, allocs.T, labels=allocs.columns, alpha=0.8)
    plt.title('Dynamic Strategy Allocation via ML Softmax Meta-Model')
    plt.ylabel('Capital Allocation (%)')
    plt.legend(loc='upper left')
    plt.margins(x=0, y=0)
    plt.show()

def plot_monthly_returns_heatmap(daily_returns: pd.Series, strategy_name: str = "Strategy"):
    """
    Phase 4/5 1: Generates a monthly returns heatmap to spot seasonality/flukes.
    """
    # Resample to monthly returns
    monthly_returns = (1 + daily_returns).resample('M').prod() - 1
    
    # Create Year and Month columns
    returns_df = pd.DataFrame({'Return': monthly_returns})
    returns_df['Year'] = returns_df.index.year
    returns_df['Month'] = returns_df.index.strftime('%b')
    
    # Pivot to format for heatmap
    heatmap_data = returns_df.pivot_table(values='Return', index='Year', columns='Month', aggfunc='sum')
    
    # Order months correctly
    months_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    heatmap_data = heatmap_data.reindex(columns=[m for m in months_order if m in heatmap_data.columns])
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(heatmap_data, annot=True, fmt=".1%", cmap='RdYlGn', center=0, cbar=False)
    plt.title(f'Monthly Net Returns: {strategy_name}')
    plt.ylabel('Year')
    plt.xlabel('Month')
    plt.show()

def generate_icm_report(backtest_ledgers: dict, starting_capital: float = 100000.0):
    """
    Generates a matrix-style terminal report mimicking institutional outputs.
    Requires passing a dictionary of the FULL backtest ledgers, not just returns.
    """
    print("\n" + "="*80)
    print(f"{'Metric':<25} | " + " | ".join([f"{name:<15}" for name in backtest_ledgers.keys()]))
    print("-" * 80)
    
    metrics_cache = {}
    
    for name, ledger in backtest_ledgers.items():
        returns = ledger['Net_Return']
        turnover = ledger['Turnover']
        
        # Calculations
        cum_ret = (1 + returns).prod() - 1
        pnl = starting_capital * cum_ret
        
        daily_rf = 0.0 / 252
        excess = returns - daily_rf
        sharpe = (excess.mean() / (excess.std() + 1e-8)) * np.sqrt(252)
        
        cum_eq = (1 + returns).cumprod() * starting_capital
        rolling_peak = cum_eq.cummax()
        max_dd_dollars = (cum_eq - rolling_peak).min()
        
        active_days = returns[returns != 0]
        hit_rate = len(active_days[active_days > 0]) / len(active_days) if len(active_days) > 0 else 0
        
        total_turnover = turnover.sum()
        avg_turnover = turnover.mean()
        
        metrics_cache[name] = {
            "Final PnL": f"${pnl:,.2f}",
            "Sharpe-like ratio": f"{sharpe:.4f}",
            "Max drawdown": f"${max_dd_dollars:,.2f}",
            "Hit rate": f"{hit_rate:.2%}",
            "Turnover (total)": f"{total_turnover:,.0f}",
            "Avg. daily turnover": f"{avg_turnover:.4f}"
        }

    # Print the Matrix Rows
    rows = ["Final PnL", "Sharpe-like ratio", "Max drawdown", "Hit rate", "Turnover (total)", "Avg. daily turnover"]
    for row in rows:
        line = f"{row:<25} | "
        for name in backtest_ledgers.keys():
            line += f"{metrics_cache[name][row]:<15} | "
        print(line)
        
    print("="*80)