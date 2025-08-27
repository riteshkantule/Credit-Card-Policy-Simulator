"""
Test script to verify the improved credit card simulation project.
Run this to check if everything is working correctly.
"""
import os
import pandas as pd
import numpy as np


def test_data_generation():
    """Test synthetic data generation."""
    print("Testing data generation...")
    
    from data_generation import synthesize_customers
    
    # Test small dataset
    customers = synthesize_customers(n=100, use_ctgan=False)
    
    # Basic checks
    assert len(customers) == 100, f"Expected 100 customers, got {len(customers)}"
    assert "customer_id" in customers.columns, "customer_id column missing"
    assert customers["annual_income"].min() > 0, "Invalid income values"
    assert customers["fico_score"].between(300, 850).all(), "Invalid FICO scores"
    
    print("✅ Data generation test passed")
    return customers


def test_modeling():
    """Test ML model training."""
    print("Testing model training...")
    
    from modeling import train_models
    
    # Create test data if needed
    if not os.path.exists("customers.parquet"):
        from data_generation import synthesize_customers
        customers = synthesize_customers(n=1000, use_ctgan=False)
        customers.to_parquet("customers.parquet", index=False)
    
    # Load and train
    customers = pd.read_parquet("customers.parquet")
    results = train_models(customers.head(500))  # Use subset for speed
    
    # Check model files exist
    for model_name in ["spend", "default", "churn"]:
        model_path = f"models/{model_name}.joblib"
        assert os.path.exists(model_path), f"Model file missing: {model_path}"
    
    print("✅ Model training test passed")
    return results


def test_simulation():
    """Test agent-based simulation."""
    print("Testing simulation...")
    
    from abm import run_abm
    
    # Load test customers
    customers = pd.read_parquet("customers.parquet").head(100)
    
    # Test policy
    policy = {
        "interest_rate": 0.18,
        "rewards_mult": 1.0,
        "credit_mult": 1.0
    }
    
    # Run short simulation
    results = run_abm(customers, policy, months=3)
    
    # Basic checks
    assert len(results) == 3, f"Expected 3 months of results, got {len(results)}"
    assert "spend" in results.columns, "spend column missing"
    assert "active" in results.columns, "active column missing"
    assert results["spend"].sum() > 0, "No spending recorded"
    
    print("✅ Simulation test passed")
    return results


def test_dashboard_components():
    """Test dashboard components without running Streamlit."""
    print("Testing dashboard components...")
    
    from simulation import baseline_vs_scenario
    
    # Load small dataset
    customers = pd.read_parquet("customers.parquet").head(50)
    
    # Test baseline vs scenario
    policy_delta = {
        "interest": 0.15,
        "rewards": 1.2,
        "credit_mult": 1.1
    }
    
    results = baseline_vs_scenario(customers, 3, policy_delta)
    
    # Check results
    scenarios = results["scenario"].unique()
    assert "Baseline" in scenarios, "Baseline scenario missing"
    assert "Scenario" in scenarios, "Alternative scenario missing"
    
    print("✅ Dashboard components test passed")
    return results


def main():
    """Run all tests."""
    print("🧪 Running Credit Card Simulator Tests")
    print("=" * 50)
    
    try:
        # Create models directory if it doesn't exist
        os.makedirs("models", exist_ok=True)
        
        # Run tests in order
        customers = test_data_generation()
        model_results = test_modeling()
        sim_results = test_simulation()
        dashboard_results = test_dashboard_components()
        
        print("\n" + "=" * 50)
        print("🎉 All tests passed! Your simulation is ready to use.")
        print("\nNext steps:")
        print("1. Run: streamlit run app.py")
        print("2. Open your browser to http://localhost:8501")
        print("3. Experiment with different policy settings")
        
        # Show sample results
        print(f"\nSample simulation results:")
        print(f"📊 Generated {len(customers)} customers")
        print(f"🎯 Trained {len(model_results)} ML models")
        print(f"⚡ Simulation completed {len(sim_results)} months")
        print(f"📈 Dashboard ready with comparative analysis")
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Make sure virtual environment is activated")
        print("2. Check that all dependencies are installed")
        print("3. Verify models directory exists")
        print("4. Run each script individually to isolate issues")
        
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)




# import pandas as pd
# from data_generation import synthesize_customers
# from abm import run_abm

# # Use a small population for speed!
# customers = synthesize_customers(n=5000, use_ctgan=False).sample(500).reset_index(drop=True)

# policy = {
#     "interest_rate": 0.18,     # 18%
#     "rewards_mult": 1.0,       # baseline multiplier
#     "credit_mult": 1.0         # baseline credit
# }

# months = 6

# print("Starting simulation...")

# # Add detailed prints inside abm.py as suggested earlier
# df_metrics = run_abm(customers, policy, months)

# print("Simulation finished!")
# print("KPI DataFrame:")
# print(df_metrics)
