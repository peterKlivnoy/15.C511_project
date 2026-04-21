import datetime
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import numpy as np

# Import existing modules
from data_module import fetch_universe_data, fetch_macro_data, engineer_macro_features
from strategies import generate_cs_momentum_signals, generate_mean_reversion_signals, generate_ts_momentum_signals, calculate_strategy_returns
from meta_model import prepare_meta_labels, train_and_predict_meta_model
from backtester import blend_allocations, run_backtest
from optimization import optimize_mean_reversion_burn_in, optimize_momentum_burn_in, optimize_ts_momentum_burn_in

warnings.filterwarnings('ignore')

def run_validation_sandbox():
    print("=== STARTING VALIDATION SANDBOX ===")
    
    # 1. Fetch the standard 10 years of data
    end = datetime.date.today()
    start = end - datetime.timedelta(days=10*365)
    
    prices, volume = fetch_universe_data(start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d'))
    macro = fetch_macro_data(start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d'), target_index=prices.index)
    ml_features = engineer_macro_features(macro)

    # 2. Define the exact Validation Timeline Splits
    # Burn-In & Train: 0 to 4 Years. | Validation: 4 to 7 Years. | (Ignored Final 3 Years)
    min_date = prices.index.min()
    train_end_date = (min_date + datetime.timedelta(days=365*4)).strftime('%Y-%m-%d')
    validation_end_date = (min_date + datetime.timedelta(days=365*7)).strftime('%Y-%m-%d')
    
    print(f"\n--- TIMELINE ARCHITECTURE ---")
    print(f"Burn-In & ML Training: {min_date.strftime('%Y-%m-%d')} to {train_end_date}")
    print(f"Validation Target:     {train_end_date} to {validation_end_date}")
    print(f"Ultimate OOS (Ignored): {validation_end_date} to {end.strftime('%Y-%m-%d')}\n")

    # 3. Optimize Base Strategies purely on the First 3 Years
    opt_mom = optimize_momentum_burn_in(prices, burn_in_days=756)
    opt_mr = optimize_mean_reversion_burn_in(prices, burn_in_days=756)
    opt_ts = optimize_ts_momentum_burn_in(prices, burn_in_days=756)

    # Generate signals
    mom_weights = generate_cs_momentum_signals(prices, window=int(opt_mom['Lookback']), K=int(opt_mom['K']))
    mr_weights = generate_mean_reversion_signals(prices, window=int(opt_mr['Lookback']), z_entry=opt_mr['Z_Score'])
    ts_mom_weights = generate_ts_momentum_signals(prices, fast_window=int(opt_ts['Fast']), slow_window=int(opt_ts['Slow']))

    base_returns = calculate_strategy_returns(prices, mom_weights, mr_weights, ts_mom_weights=ts_mom_weights)

    # Set up our testing dictionary
    configs_to_test = {
        "1. Daily / 5-Day Horizon / Shallow": {"horizon": 5, "depth": 4, "freq": "D"},
        "2. Weekly / 10-Day Horizon / Medium": {"horizon": 10, "depth": 6, "freq": "D"},
        "3. Monthly / 21-Day Horizon / Deep": {"horizon": 21, "depth": 8, "freq": "M"},
        "4. Monthly / 60-Day Horizon / Deep": {"horizon": 60, "depth": 8, "freq": "M"}
    }
    
    validation_equity_curves = pd.DataFrame()
    validation_returns = pd.DataFrame()   
    val_dates = prices.loc[train_end_date:validation_end_date].index

    # -> MOVED BASELINE HERE <-
    print("\nRunning Baseline Mean Reversion...")
    baseline_bt = run_backtest(prices, mr_weights.loc[val_dates] / 30.0, transaction_cost_bps=2.0)
    baseline_equity = baseline_bt['Equity_Curve']
    validation_equity_curves["Baseline: Mean Reversion Only"] = baseline_equity
    validation_returns["Baseline: Mean Reversion Only"] = baseline_bt['Net_Return']

    # 4. Loop through Meta-Model configurations!
    for name, config in configs_to_test.items():
        print(f"\nTesting Configuration: {name}")
        
        # A. Label the Target Horizon
        temp_labels = prepare_meta_labels(base_returns, horizon=config["horizon"])
        
        # B. Train Meta-Model on Years 0-4
        dyn_allocs, rf_model = train_and_predict_meta_model(
            ml_features, temp_labels, 
            split_date=train_end_date, 
            max_depth=config["depth"], 
            n_estimators=150
        )
        
        # C. Blend Allocations strictly isolating the validation dates
        val_allocs = dyn_allocs.loc[val_dates]
        blended_target = blend_allocations(mom_weights, ts_mom_weights, mr_weights, val_allocs, rebalance_freq=config["freq"])
        
        # D. Run Backtest
        bt_val = run_backtest(prices, blended_target, transaction_cost_bps=2.0)
        validation_equity_curves[name] = bt_val['Equity_Curve']
        validation_returns[name] = bt_val['Net_Return']
        
        # Plot the 4-panel dashboard for this exact configuration!
        plot_validation_dashboard(
            name=name, 
            rf_model=rf_model, 
            ml_features=ml_features, 
            allocations=val_allocs, 
            equity_curve=bt_val['Equity_Curve'], 
            returns=bt_val['Net_Return'],
            baseline_equity=baseline_equity
        )


    # 5. Plot the Unified Sandbox Results
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(14, 8))
    
    for col in validation_equity_curves.columns:
        linewidth = 2.5 if "Monthly" in col else 1.5
        linestyle = '--' if "Baseline" in col else '-'
        plt.plot(validation_equity_curves.index, validation_equity_curves[col], 
                 label=col, linewidth=linewidth, linestyle=linestyle)
        
    plt.title("ML Meta-Model Architecture Validation (Unseen Data: Years 4-7)", fontsize=16, fontweight='bold')
    plt.ylabel("Validation Cumulative Equity", fontsize=12)
    plt.xlabel("Date", fontsize=12)
    plt.legend(loc="upper left", fontsize=10)
    plt.tight_layout()
    plt.show()

def plot_validation_dashboard(name: str, rf_model, ml_features: pd.DataFrame, 
                              allocations: pd.DataFrame, equity_curve: pd.Series, 
                              returns: pd.Series, baseline_equity: pd.Series):
    """
    Compiles Feature Importance, Allocations, Equity Curve, and a Heatmap into a single 2x2 dashboard.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(f"ML Validation Dashboard: {name}", fontsize=20, fontweight='bold', y=0.98)
    
    # --- Top Left: Feature Importance ---
    ax1 = plt.subplot(2, 2, 1)
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)
    ax1.barh(range(len(indices)), importances[indices], color='tab:blue', align='center')
    ax1.set_yticks(range(len(indices)))
    ax1.set_yticklabels([list(ml_features.columns)[i] for i in indices])
    ax1.set_title('Random Forest Feature Importances')
    
    # --- Top Right: Stacked Allocation Rotation ---
    ax2 = plt.subplot(2, 2, 2)
    allocs = allocations.div(allocations.sum(axis=1), axis=0) # Normalize
    ax2.stackplot(allocs.index, allocs.T, labels=allocs.columns, alpha=0.8)
    ax2.set_title('Dynamic Strategy Rotations')
    ax2.set_ylabel('Capital Allocation (%)')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.margins(x=0, y=0)
    
    # --- Bottom Left: Equity Curve vs Baseline ---
    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(equity_curve.index, equity_curve, label='ML Ensemble', linewidth=2.0, color='purple')
    ax3.plot(baseline_equity.index, baseline_equity, label='Baseline (Mean Rev)', linewidth=1.5, linestyle='--', color='gray')
    ax3.set_title('Validation Sandbox Equity Curve')
    ax3.set_ylabel('Portfolio Value')
    ax3.legend(loc="upper left")
    
    # --- Bottom Right: Monthly Returns Heatmap ---
    ax4 = plt.subplot(2, 2, 4)
    monthly_returns = (1 + returns).resample('M').prod() - 1
    returns_df = pd.DataFrame({'Return': monthly_returns})
    returns_df['Year'] = returns_df.index.year
    returns_df['Month'] = returns_df.index.strftime('%b')
    heatmap_data = returns_df.pivot_table(values='Return', index='Year', columns='Month', aggfunc='sum')
    months_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    heatmap_data = heatmap_data.reindex(columns=[m for m in months_order if m in heatmap_data.columns])
    sns.heatmap(heatmap_data, annot=True, fmt=".1%", cmap='RdYlGn', center=0, cbar=False, ax=ax4)
    ax4.set_title('Monthly Strategy Returns')
    ax4.set_ylabel('Year')
    ax4.set_xlabel('Month')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Shrink slightly to fit suptitle
    plt.show()

if __name__ == "__main__":
    run_validation_sandbox()