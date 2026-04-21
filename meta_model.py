import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def prepare_meta_labels(portfolio_returns: pd.DataFrame, horizon: int = 5) -> pd.Series:
    """
    Step 3.1: The Target Variable.
    Calculates the 5-day forward cumulative return for both strategies.
    Label 1.0 if Momentum out-performs, Label 0.0 if Mean Reversion out-performs.
    """
    print(f"Calculating {horizon}-day forward returns for strategy labeling...")
    
    # Calculate mathematically accurate cumulative returns over the horizon: (1+r1)*(1+r2)... - 1
    # We calculate it on a rolling basis
    rolling_returns = (1 + portfolio_returns).rolling(window=horizon).apply(np.prod, raw=True) - 1
    
    # SHIFT BACKWARDS: We want to know what the next 5 days will do relative to today's close
    forward_returns = rolling_returns.shift(-horizon)
    
    # MULTI-CLASS TARGET: 
    # idxmax returns the column name of the highest return (e.g., 'TS_Momentum', 'Mean_Reversion')
    # We map it to numeric classes: 0, 1, 2
    label_map = {'Mean_Reversion': 0, 'CS_Momentum': 1, 'TS_Momentum': 2}
    labels = forward_returns.idxmax(axis=1).map(label_map)
    
    # The final `horizon` days will have look-ahead NaNs safely injected by the shift. 
    # We must explicitly convert those trailing days to NaN so we don't train on garbage.
    labels.loc[forward_returns.isna().any(axis=1)] = np.nan
    
    return labels

def train_and_predict_meta_model(ml_features: pd.DataFrame, labels: pd.Series, 
                                 split_date: str = '2021-01-01', 
                                 n_estimators: int = 100,      # <-- MODULAR
                                 max_depth: int = 4):          # <-- MODULAR
    """
    Step 3.2: The Output & The Trap.
    Trains the Random Forest on historical data (before split_date).
    Evaluates on both train AND test sets to check for overfitting.
    Returns weight allocations for the full entire timeline.
    """
    print(f"Training Meta-Model with chronological split at {split_date}...")
    
    # Combine to ensure matching indices and cleanly drop NaNs
    data = ml_features.copy()
    data['Target'] = labels
    data = data.dropna()
    
    # Define X (features) and Y (target)
    X = data.drop(columns=['Target'])
    y = data['Target']
    
    # STRICT CHRONOLOGICAL SPLIT (The Trap Avoided)
    X_train = X.loc[:split_date]
    y_train = y.loc[:split_date]
    X_test = X.loc[split_date:]
    y_test = y.loc[split_date:]
    
    # Feature Scaling: Fit strictly on train data to prevent future variance leakage
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), index=X_train.index, columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X.columns)
    
    # Also scale the entire feature set for final full-timeline output
    X_full_scaled = pd.DataFrame(scaler.transform(X), index=X.index, columns=X.columns)
    
    # Initialize Meta-Model (Random Forest)
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight='balanced', random_state=42)
    rf.fit(X_train_scaled, y_train)
    
    # --- DIAGNOSTIC: Evaluate accuracy on the In-Sample Training Set ---
    train_preds = rf.predict(X_train_scaled)
    print("\n--- Meta-Model IN-SAMPLE (Training) Performance ---")
    print(f"Classification Accuracy: {accuracy_score(y_train, train_preds):.2%}")
    print(classification_report(y_train, train_preds))
    
    # --- Evaluate accuracy on the Out-of-Sample Test Set ---
    test_preds = rf.predict(X_test_scaled)
    print("\n--- Meta-Model OUT-OF-SAMPLE (Testing) Performance ---")
    print(f"Classification Accuracy: {accuracy_score(y_test, test_preds):.2%}")
    print(classification_report(y_test, test_preds))
    
    # THE OUTPUT: Dynamic Capital Allocation via Probabilities for the ENTIRE timeline
    # predict_proba gives an array: [Probability of 0, Probability of 1]
    probs = rf.predict_proba(X_test_scaled)
    
    allocations = pd.DataFrame(index=X_test.index)
    allocations['MR_Weight'] = probs[:, 0]
    allocations['CS_Mom_Weight'] = probs[:, 1]
    
    # Catch the 3rd index safely (only if probabilities actually generated 3 classes!)
    if probs.shape[1] > 2: 
        allocations['TS_Mom_Weight'] = probs[:, 2]
    else:
        allocations['TS_Mom_Weight'] = 0.0
    
    return allocations, rf

if __name__ == "__main__":
    print("Meta-Model blueprint successfully initialized.")