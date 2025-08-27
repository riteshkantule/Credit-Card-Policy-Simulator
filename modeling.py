"""
Train ML models for spend, default, and churn using synthetic history.
Improved with more realistic target generation and better model performance.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

rng = np.random.default_rng(42)


def _prep_pipeline(task="reg"):
    """Create preprocessing and model pipeline."""
    cat_features = ["gender"]
    num_features = ["age", "annual_income", "credit_limit", "fico_score"]
    
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_features)
    ])
    
    if task == "reg":
        model = GradientBoostingRegressor(
            n_estimators=100, 
            max_depth=6, 
            learning_rate=0.1,
            random_state=42
        )
    else:
        model = GradientBoostingClassifier(
            n_estimators=100, 
            max_depth=6, 
            learning_rate=0.1,
            random_state=42
        )
    
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def create_realistic_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create more realistic, gradual targets with noise and probability-based outcomes."""
    df = df.copy()
    n = len(df)
    
    # SPEND: Base spending related to credit limit and income, with noise
    base_spend_rate = 0.02 + (df["fico_score"] - 600) / 2200 * 0.03  # 2-5% of limit monthly
    income_factor = np.log(df["annual_income"] / 50000).clip(-0.5, 0.5)
    age_factor = np.where(df["age"] < 30, 1.2, np.where(df["age"] > 60, 0.8, 1.0))
    
    df["monthly_spend"] = (
        df["credit_limit"] * base_spend_rate * 
        (1 + income_factor * 0.3) * age_factor *
        rng.normal(1, 0.3, n).clip(0.1, 3.0)
    ).round().astype(int)
    
    # DEFAULT: Probability-based, more gradual
    # Higher probability for low FICO, high utilization
    base_default_prob = np.where(
        df["fico_score"] < 620, 0.15,
        np.where(df["fico_score"] < 680, 0.08, 0.02)
    )
    
    # Adjust for income
    income_adj = np.where(df["annual_income"] < 30000, 1.5, 
                         np.where(df["annual_income"] > 80000, 0.5, 1.0))
    
    final_default_prob = (base_default_prob * income_adj).clip(0.01, 0.3)
    df["y_default"] = rng.binomial(1, final_default_prob, n)
    
    # CHURN: Based on low engagement, poor service experience
    base_churn_prob = np.where(
        df["annual_income"] < 40000, 0.12,
        np.where(df["fico_score"] > 750, 0.04, 0.08)
    )
    
    age_churn_factor = np.where(df["age"] < 25, 1.4, 
                               np.where(df["age"] > 65, 1.2, 1.0))
    
    final_churn_prob = (base_churn_prob * age_churn_factor).clip(0.02, 0.25)
    df["y_churn"] = rng.binomial(1, final_churn_prob, n)
    
    return df


def train_models(df_customers: pd.DataFrame, out_dir="models"):
    """Train and save all models with improved targets."""
    # Create output directory
    os.makedirs(out_dir, exist_ok=True)
    
    # Generate realistic targets
    df = create_realistic_targets(df_customers)
    
    # Prepare features
    feature_cols = ["gender", "age", "annual_income", "credit_limit", "fico_score"]
    X = df[feature_cols]
    
    # Train models
    models_config = [
        ("spend", "monthly_spend", "reg"),
        ("default", "y_default", "clf"),
        ("churn", "y_churn", "clf")
    ]
    
    results = {}
    
    for name, target, task_type in models_config:
        print(f"\nTraining {name} model...")
        
        y = df[target]
        pipeline = _prep_pipeline(task_type)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y if task_type == "clf" else None
        )
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Evaluate
        train_score = pipeline.score(X_train, y_train)
        test_score = pipeline.score(X_test, y_test)
        
        # Save model
        model_path = f"{out_dir}/{name}.joblib"
        joblib.dump(pipeline, model_path)
        
        results[name] = {
            "train_score": train_score,
            "test_score": test_score,
            "model_path": model_path
        }
        
        print(f"{name:8s}: train-score={train_score:.3f}, test-score={test_score:.3f}")
        
        # For classification, show additional metrics
        if task_type == "clf":
            y_pred = pipeline.predict(X_test)
            print(f"Classification Report for {name}:")
            print(classification_report(y_test, y_pred))
    
    print(f"\nAll models saved to {out_dir}/")
    return results


if __name__ == "__main__":
    # Load customers
    if os.path.exists("customers.parquet"):
        customers = pd.read_parquet("customers.parquet")
        print(f"Loaded {len(customers)} customers from customers.parquet")
    else:
        print("customers.parquet not found. Run data_generation.py first.")
        exit(1)
    
    # Train models
    results = train_models(customers)
    
    print("\nTraining completed successfully!")
    print("You can now run the Streamlit app with: streamlit run app.py")













# """
# Train ML models for spend, default, and churn using synthetic history.
# """
# import joblib, numpy as np, pandas as pd
# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline  import Pipeline
# from sklearn.preprocessing import OneHotEncoder, StandardScaler
# from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
# from sklearn.model_selection import train_test_split


# def _prep(df, y, task="reg"):
#     cat, num = ["gender"], ["age", "annual_income", "credit_limit", "fico_score"]
#     pre = ColumnTransformer([
#         ("num", StandardScaler(), num),
#         ("cat", OneHotEncoder(drop="if_binary"), cat)
#     ])
#     model = (GradientBoostingRegressor() if task == "reg"
#              else GradientBoostingClassifier())
#     return Pipeline([("pre", pre), ("model", model)]), df[num + cat], df[y]


# def train(df_customers: pd.DataFrame, out_dir="models"):
#     df = df_customers.copy()
#     # naive targets
#     df["y_spend"]   = np.random.gamma(2.5, 0.15, len(df)) * df["credit_limit"]
#     df["y_default"] = (df["fico_score"] < 640).astype(int)
#     df["y_churn"]   = (df["annual_income"] < 40_000).astype(int)

#     tasks = [("spend", "y_spend", "reg"),
#              ("default", "y_default", "clf"),
#              ("churn", "y_churn", "clf")]

#     for name, target, mode in tasks:
#         pipe, X, y = _prep(df, target, "reg" if mode == "reg" else "clf")
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42)
#         pipe.fit(X_train, y_train)
#         joblib.dump(pipe, f"{out_dir}/{name}.joblib")
#         print(f"{name:8s}:  train-R²={pipe.score(X_train,y_train):.2f}   test-R²={pipe.score(X_test,y_test):.2f}")


# if __name__ == "__main__":
#     c = pd.read_parquet("customers.parquet")
#     train(c)
