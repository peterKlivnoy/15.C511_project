import datetime
import pandas as pd
import warnings

# Import our custom modules
from data_module import fetch_universe_data, fetch_macro_data, engineer_macro_features
from strategies import generate_cs_momentum_signals, generate_mean_reversion_signals, generate_ts_momentum_signals, calculate_strategy_returns
from meta_model import prepare_meta_labels, train_and_predict_meta_model
from backtester import blend_allocations, run_backtest
from analytics import (
    generate_icm_report, 
    plot_backtest_results,
    plot_macro_regimes,              # NEW
    plot_feature_correlation,        # NEW
    plot_rolling_sharpe,             # NEW
    plot_base_equity_curves,         # NEW: 10-year base curves
    plot_feature_importance,         # NEW
    plot_allocation_rotation,        # NEW
    plot_monthly_returns_heatmap     # NEW
)
from optimization import optimize_mean_reversion_burn_in, optimize_momentum_burn_in, optimize_ts_momentum_burn_in, optimize_meta_pipeline_in_sample

warnings.filterwarnings('ignore')

def main():
    print("=== STARTING QUANTITATIVE PIPELINE ===")
    
    # -----------------------------------------------------
    # PHASE 1: Data Ingestion & Feature Engineering
    # -----------------------------------------------------
    end = datetime.date.today()
    start = end - datetime.timedelta(days=10*365)
    start_str, end_str = start.strftime('%Y-%m-%d'), end.strftime('%Y-%m-%d')
    
    prices, volume = fetch_universe_data(start_str, end_str)
    macro = fetch_macro_data(start_str, end_str, target_index=prices.index)
    ml_features = engineer_macro_features(macro)
    
    # -----------------------------------------------------
    # PHASE 1.5: In-Sample Hyperparameter Optimization
    # -----------------------------------------------------
    print("\n--- Phase 1.5: In-Sample Hyperparameter Optimization ---")
    opt_mom = optimize_momentum_burn_in(prices, burn_in_days=756)
    opt_mr = optimize_mean_reversion_burn_in(prices, burn_in_days=756)
    opt_ts = optimize_ts_momentum_burn_in(prices, burn_in_days=756) # ADD THIS

    # -----------------------------------------------------
    # PHASE 2: Base Strategy Generation
    # -----------------------------------------------------
    # Generating with base default parameters for now
    mom_weights = generate_cs_momentum_signals(prices, window=int(opt_mom['Lookback']), K=int(opt_mom['K']))
    mr_weights = generate_mean_reversion_signals(prices, window=int(opt_mr['Lookback']), z_entry=opt_mr['Z_Score'])
    
    # NEW: Add TS Momentum with OPTIMIZED parameters
    ts_mom_weights = generate_ts_momentum_signals(prices, fast_window=int(opt_ts['Fast']), slow_window=int(opt_ts['Slow']))

    # Pass all 3
    base_returns = calculate_strategy_returns(prices, mom_weights, mr_weights, ts_mom_weights=ts_mom_weights)
    
    # -----------------------------------------------------
    # NEW DIAGNOSTIC PLOTS: Phase 1 & 2
    # -----------------------------------------------------
    print("\n--- Generating Phase 1 & 2 Diagnostic Plots ---")
    plot_macro_regimes(macro)
    plot_feature_correlation(ml_features)
    
    # NEW: Plot 10-Year historical equity curve and rolling 6M Sharpe for baselines
    plot_base_equity_curves(base_returns)
    plot_rolling_sharpe(base_returns, window=126)
    
    # -----------------------------------------------------
    # PHASE 3: Meta-Model Training
    # -----------------------------------------------------
    split_date = (prices.index.min() + datetime.timedelta(days=365*7)).strftime('%Y-%m-%d')
    
    # REVERTED TO ORIGINAL BASE SETTINGS (Daily, 5-Day Horizon, Shallow Tree)
    labels = prepare_meta_labels(base_returns, horizon=5)
    
    dynamic_allocations_oos, rf_model = train_and_predict_meta_model(
        ml_features, 
        labels, 
        split_date=split_date, 
        max_depth=4, 
        n_estimators=100
    )
    
    # -----------------------------------------------------
    # NEW DIAGNOSTIC PLOTS: Phase 3
    # -----------------------------------------------------
    print("\n--- Generating Phase 3 Model Diagnostic Plots ---")
    plot_feature_importance(rf_model, feature_names=list(ml_features.columns))
    plot_allocation_rotation(dynamic_allocations_oos)
    
    # -----------------------------------------------------
    # PHASE 4 & 5: Isolate Out-Of-Sample (Testing) Phase
    # -----------------------------------------------------
    print("\n--- Running Core Backtests (Strictly OUT-OF-SAMPLE) ---")
    out_of_sample_dates = dynamic_allocations_oos.index
    
    # Executing with 0.0 bps transaction cost
    mom_bt_oos = run_backtest(prices, mom_weights.loc[out_of_sample_dates], transaction_cost_bps=0.0)
    mr_bt_oos = run_backtest(prices, mr_weights.loc[out_of_sample_dates] / 30.0, transaction_cost_bps=0.0)
    
    ts_bt_oos = run_backtest(prices, ts_mom_weights.loc[out_of_sample_dates], transaction_cost_bps=0.0)

    # Pass all 3 into the blender (Original Daily ML Weighting)
    blended_target = blend_allocations(
        mom_weights, ts_mom_weights, mr_weights, dynamic_allocations_oos, rebalance_freq="D"
    )
    ml_bt_oos = run_backtest(prices, blended_target, transaction_cost_bps=0.0)
    
    backtest_returns_oos = pd.DataFrame({
        'CS_Momentum': mom_bt_oos['Net_Return'],
        'TS_Momentum': ts_bt_oos['Net_Return'],     # <-- ADDED
        'Mean_Reversion': mr_bt_oos['Net_Return'], 
        'ML_Ensemble': ml_bt_oos['Net_Return']
    })
    
    equity_curves_oos = pd.DataFrame({
        'CS_Momentum': mom_bt_oos['Equity_Curve'], 
        'TS_Momentum': ts_bt_oos['Equity_Curve'],   # <-- ADDED
        'Mean_Reversion': mr_bt_oos['Equity_Curve'], 
        'ML_Ensemble': ml_bt_oos['Equity_Curve']
    })

    # -----------------------------------------------------
    # PHASE 4 & 5: Isolate In-Sample (Training) Phase 
    # -----------------------------------------------------
    print("\n--- Running Core Backtests (Strictly IN-SAMPLE) ---")
    in_sample_dates = prices.loc[:split_date].index
    
    mom_bt_is = run_backtest(prices, mom_weights.loc[in_sample_dates], transaction_cost_bps=0.0)
    mr_bt_is = run_backtest(prices, mr_weights.loc[in_sample_dates] / 30.0, transaction_cost_bps=0.0)
    ts_bt_is = run_backtest(prices, ts_mom_weights.loc[in_sample_dates], transaction_cost_bps=0.0) # <-- ADDED
    
    # Note: We omit the ML Ensemble from the training plot so you clearly see the raw strategies
    backtest_returns_is = pd.DataFrame({
        'CS_Momentum': mom_bt_is['Net_Return'], 
        'TS_Momentum': ts_bt_is['Net_Return'],      # <-- ADDED
        'Mean_Reversion': mr_bt_is['Net_Return']
    })
    
    equity_curves_is = pd.DataFrame({
        'CS_Momentum': mom_bt_is['Equity_Curve'],
        'TS_Momentum': ts_bt_is['Equity_Curve'],    # <-- ADDED
        'Mean_Reversion': mr_bt_is['Equity_Curve']
    })

    # -----------------------------------------------------
    # OUTPUT: Separate Clear Analytics
    # -----------------------------------------------------
    print("\n\n======== OUT OF SAMPLE (TESTING) METRICS ========")
    # Package the full ledgers that contain the turnover info
    oos_ledgers = {
        'CS_Momentum': mom_bt_oos,
        'TS_Momentum': ts_bt_oos,
        'Mean_Reversion': mr_bt_oos,
        'ML_Ensemble': ml_bt_oos
    }
    generate_icm_report(oos_ledgers, starting_capital=100000.0)

    # Reconstruct OOS net returns dataframe
    oos_returns = pd.DataFrame({
        'CS_Momentum': mom_bt_oos['Net_Return'],
        'TS_Momentum': ts_bt_oos['Net_Return'],
        'Mean_Reversion': mr_bt_oos['Net_Return'],
        'ML_Ensemble': ml_bt_oos['Net_Return']
    })

    # Plot Out-Of-Sample Equity Curves & Rolling Sharpe (including ML Ensemble)
    plot_backtest_results(equity_curves_oos)
    plot_rolling_sharpe(oos_returns, window=126)

if __name__ == "__main__":
    main()