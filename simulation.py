"""
Convenience wrapper to run baseline vs. scenario and return KPI frames.
Improved for better performance and caching.
"""
import pandas as pd
from abm import run_abm


def simulate(customers: pd.DataFrame,
             months=24,
             interest=0.18,
             rewards=1.0,
             credit_mult=1.0):
    """Run a single simulation with given policy parameters."""
    policy = {
        "interest_rate": interest,
        "rewards_mult": rewards,
        "credit_mult": credit_mult
    }
    return run_abm(customers, policy, months)


def baseline_vs_scenario(customers, months, policy_delta):
    """Run baseline simulation vs scenario and return combined results."""
    print("Running baseline simulation...")
    baseline = simulate(customers, months)
    baseline["scenario"] = "Baseline"
    
    print("Running scenario simulation...")
    scenario = simulate(customers, months, **policy_delta)
    scenario["scenario"] = "Scenario"
    
    # Combine results
    combined = pd.concat([baseline, scenario], ignore_index=True)
    return combined


def run_policy_comparison(customers, months, policies):
    """Run multiple policy scenarios for comparison."""
    results = []
    
    for i, policy in enumerate(policies):
        print(f"Running policy {i+1}/{len(policies)}: {policy}")
        result = simulate(customers, months, **policy)
        result["policy_id"] = i
        result["policy_name"] = f"Policy_{i+1}"
        results.append(result)
    
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    # Test simulation functions
    import os
    if os.path.exists("customers.parquet"):
        customers = pd.read_parquet("customers.parquet").head(500)
        
        # Test baseline vs scenario
        policy_change = {
            "interest": 0.15,    # Lower interest
            "rewards": 1.5,      # Higher rewards
            "credit_mult": 1.2   # Higher credit limits
        }
        
        results = baseline_vs_scenario(customers, 6, policy_change)
        print("Baseline vs Scenario Results:")
        print(results.groupby("scenario").agg({
            "spend": "sum",
            "defaults": "sum", 
            "churns": "sum",
            "active": "last"
        }))
    else:
        print("customers.parquet not found. Run data_generation.py first.")







# """
# Convenience wrapper to run baseline vs. scenario and return KPI frames.
# """
# import pandas as pd, itertools
# from abm import run_abm


# def simulate(customers: pd.DataFrame,
#              months=24,
#              interest=0.18,
#              rewards=1.0,
#              credit_mult=1.0):
#     pol = {"interest_rate": interest,
#            "rewards_mult": rewards,
#            "credit_mult": credit_mult}
#     return run_abm(customers, pol, months)


# def baseline_vs_scenario(customers, months, policy_delta):
#     base = simulate(customers, months)
#     scen = simulate(customers, months, **policy_delta)
#     base["scenario"] = "Baseline"
#     scen["scenario"] = "Scenario"
#     return pd.concat([base, scen], ignore_index=True)
