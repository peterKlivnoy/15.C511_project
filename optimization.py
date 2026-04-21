import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# Import from your other modules
from strategies import generate_cs_momentum_signals, generate_mean_reversion_signals, calculate_strategy_returns, generate_ts_momentum_signals
from analytics import calculate_performance_metrics

def plot_sensitivity_heatmap(results_df: pd.DataFrame, title: str):
    """
    Step 6.1: Sensitivity Plots ("The Wow Factor")
    Plots a 2D Heatmap to show the Investment Committee the "Robust Plateau".
    """
    # Pivot down to a 2D matrix for heatmap
    heatmap_data = results_df.pivot(index='Lookback', columns='Z_Score', values='Sharpe_Ratio')
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(heatmap_data, annot=True, cmap='RdYlGn', fmt=".2f", cbar_kws={'label': 'Sharpe Ratio'})
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('Lookback Window (Days)', fontsize=12)
    plt.xlabel('Entry Z-Score Threshold', fontsize=12)
    plt.tight_layout()
    plt.show()

def optimize_mean_reversion_burn_in(prices: pd.DataFrame, burn_in_days: int = 756):
    """
    Step 6.2: Strategy Parameter Grid Search.
    Isolates the first 3 years (756 trading days) to find base strategy parameters
    WITHOUT leaking future data to the ML model.
    """
    print(f"Running In-Sample Grid Search on first {burn_in_days} days...")
    in_sample_prices = prices.iloc[:burn_in_days]
    
    lookbacks = [10, 15, 20, 25, 30]
    z_scores = [1.5, 1.75, 2.0, 2.25, 2.5]
    
    results = []
    
    # We must mock momentum weights just to use the calculate_returns function easily
    dummy_mom = pd.DataFrame(0.0, index=in_sample_prices.index, columns=in_sample_prices.columns)
    
    for window in lookbacks:
        for z in z_scores:
            # Generate signals with the specific parameters
            mr_weights = generate_mean_reversion_signals(in_sample_prices, window=window, z_entry=z)
            
            # Calculate purely the MR returns
            base_returns = calculate_strategy_returns(in_sample_prices, dummy_mom, mr_weights)
            mr_returns = base_returns['Mean_Reversion']
            
            # Eval Sharpe Ratio safely
            metrics = calculate_performance_metrics(mr_returns)
            
            results.append({
                'Lookback': window,
                'Z_Score': z,
                'Sharpe_Ratio': metrics['Sharpe_Ratio']
            })
            
    results_df = pd.DataFrame(results)
    
    # Identify the optimal combination
    best_params = results_df.loc[results_df['Sharpe_Ratio'].idxmax()]
    print(f"\nOptimal In-Sample Parameters: Lookback={best_params['Lookback']}, Z-Score={best_params['Z_Score']}")
    
    # Plot the Robust Plateau
    plot_sensitivity_heatmap(results_df, "Mean Reversion Sensitivity: In-Sample Sharpe Ratio")
    
    return best_params

def optimize_meta_model_walk_forward(X_train: pd.DataFrame, y_train: pd.Series):
    """
    Step 6.3: Walk-Forward Optimization for ML (TimeSeriesSplit).
    """
    print("\nRunning Walk-Forward Optimization on Random Forest...")
    
    # TimeSeriesSplit ensures we never train on future data iteratively
    tscv = TimeSeriesSplit(n_splits=5)
    
    # The parameters you defined
    param_grid = {
        'max_depth': [3, 4, 5],
        'min_samples_leaf': [20, 50, 100],
        'n_estimators': [100, 200]
    }
    
    rf = RandomForestClassifier(class_weight='balanced', random_state=42)
    
    # GridSearchCV utilizing chronological splits
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=tscv,
        scoring='accuracy',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print("Optimal Meta-Model Hyperparameters:")
    print(grid_search.best_params_)
    print(f"Walk-Forward Cross-Validation Accuracy: {grid_search.best_score_:.2%}")
    
    return grid_search.best_estimator_


def optimize_momentum_burn_in(prices: pd.DataFrame, burn_in_days: int = 756):
    print(f"Running In-Sample Momentum Grid Search on first {burn_in_days} days...")
    in_sample_prices = prices.iloc[:burn_in_days]
    
    windows = [60, 90, 126, 200, 252]
    k_values = [3, 4, 5, 6, 8]
    results = []
    
    dummy_mr = pd.DataFrame(0.0, index=in_sample_prices.index, columns=in_sample_prices.columns)
    
    for w in windows:
        for k in k_values:
            mom_weights = generate_cs_momentum_signals(in_sample_prices, window=w, K=k)
            base_returns = calculate_strategy_returns(in_sample_prices, mom_weights, dummy_mr)
            
            metrics = calculate_performance_metrics(base_returns['CS_Momentum'])
            results.append({
                'Lookback': w, 'K': k, 'Sharpe_Ratio': metrics['Sharpe_Ratio']
            })
            
    results_df = pd.DataFrame(results)
    best_params = results_df.loc[results_df['Sharpe_Ratio'].idxmax()]
    print(f"Optimal In-Sample Momentum: Lookback={best_params['Lookback']}, K={best_params['K']}")
    return best_params


def optimize_ts_momentum_burn_in(prices: pd.DataFrame, burn_in_days: int = 756):
    print(f"Running In-Sample TS Momentum Grid Search on first {burn_in_days} days...")
    in_sample_prices = prices.iloc[:burn_in_days]
    
    fast_windows = [10, 20, 50]
    slow_windows = [100, 200, 252]
    results = []
    
    # Mocking MR and CS variables
    dummy_mr = pd.DataFrame(0.0, index=in_sample_prices.index, columns=in_sample_prices.columns)
    dummy_cs = pd.DataFrame(0.0, index=in_sample_prices.index, columns=in_sample_prices.columns)
    
    for fast in fast_windows:
        for slow in slow_windows:
            if fast >= slow:
                continue # Skip invalid combinations
                
            ts_weights = generate_ts_momentum_signals(in_sample_prices, fast_window=fast, slow_window=slow)
            
            # Note passing the dummy variables to the other params
            base_returns = calculate_strategy_returns(in_sample_prices, dummy_cs, dummy_mr, ts_mom_weights=ts_weights)
            
            metrics = calculate_performance_metrics(base_returns['TS_Momentum'])
            results.append({
                'Fast': fast, 'Slow': slow, 'Sharpe_Ratio': metrics['Sharpe_Ratio']
            })
            
    results_df = pd.DataFrame(results)
    best_params = results_df.loc[results_df['Sharpe_Ratio'].idxmax()]
    print(f"Optimal In-Sample TS Momentum: Fast={int(best_params['Fast'])}, Slow={int(best_params['Slow'])}")
    return best_params


def optimize_meta_pipeline_in_sample(base_returns: pd.DataFrame, ml_features: pd.DataFrame, split_date: str):
    """
    Optimizes the Meta-Model's Horizon and Decision Tree Depth using Walk-Forward CV.
    Strictly restricted to In-Sample data (before split_date).
    """
    from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
    from sklearn.ensemble import RandomForestClassifier
    from meta_model import prepare_meta_labels
    
    print("\n--- Running Walk-Forward Optimization for Meta-Model Horizon & Depth ---")
    
    horizons_to_test = [5, 10, 21] # e.g., 1-week, 2-week, 1-month
    best_score = -1.0
    best_params = {}
    
    # Restrict to strictly In-Sample data
    train_returns = base_returns.loc[:split_date]
    train_features = ml_features.loc[:split_date]
    
    for h in horizons_to_test:
        # Generate labels for this specific horizon
        train_labels = prepare_meta_labels(train_returns, horizon=h)
        
        # Clean NaNs caused by the horizon shift
        valid_idx = train_labels.dropna().index
        X_train = train_features.loc[valid_idx]
        y_train = train_labels.loc[valid_idx]
        
        # Scikit-Learn Walk-Forward CV
        tscv = TimeSeriesSplit(n_splits=3)
        rf = RandomForestClassifier(class_weight='balanced', random_state=42)
        
        # Test different tree depths and sizes without leaking future data
        param_grid = {
            'max_depth': [4, 6, 8],
            'n_estimators': [100, 200]
        }
        
        grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=tscv, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        if grid_search.best_score_ > best_score:
            best_score = grid_search.best_score_
            best_params = {
                'horizon': h,
                'max_depth': grid_search.best_params_['max_depth'],
                'n_estimators': grid_search.best_params_['n_estimators']
            }
            
    print(f"Optimal Meta-Model Pipeline: Horizon={best_params['horizon']} days, Max Depth={best_params['max_depth']}")
    return best_params


if __name__ == "__main__":
    print("Optimization toolkit ready to execute Optimization module.")