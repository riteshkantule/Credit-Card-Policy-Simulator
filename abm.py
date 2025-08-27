"""
Mesa ABM: each CustomerAgent decides monthly spend, pays bill,
may default or churn depending on policy variables and personal traits.
FIXED: Proper spend tracking, gradual events, realistic behavior.
"""
from mesa import Agent, Model
from mesa.time import RandomActivation
import numpy as np
import pandas as pd
import joblib
import os

rng = np.random.default_rng(42)


class CustomerAgent(Agent):
    def __init__(self, unique_id, model, row):
        super().__init__(unique_id, model)
        self.attr = row.to_dict()
        self.balance = 0
        self.active = True
        self.months_active = 0
        
        # Store original values to avoid compound changes
        self.original_credit_limit = self.attr["credit_limit"]
        self.monthly_default_prob = 0.01  # Base monthly default probability
        self.monthly_churn_prob = 0.01    # Base monthly churn probability

    def step(self):
        if not self.active:
            return
        
        self.months_active += 1
        
        # Update credit limit based on policy (but don't compound)
        current_limit = self.original_credit_limit * self.model.policy["credit_mult"]
        self.attr["credit_limit"] = current_limit
        
        # Create DataFrame for ML prediction
        X = pd.DataFrame([{
            "gender": self.attr["gender"],
            "age": self.attr["age"], 
            "annual_income": self.attr["annual_income"],
            "credit_limit": self.attr["credit_limit"],
            "fico_score": self.attr["fico_score"]
        }])
        
        # Predict monthly spending
        try:
            base_spend = self.model.models["spend"].predict(X)[0]
            # Apply rewards multiplier (higher rewards = more spending)
            spend = base_spend * self.model.policy["rewards_mult"]
            
            # Don't exceed available credit
            available_credit = current_limit - self.balance
            actual_spend = min(spend, max(0, available_credit))
            
            # Update balance and record spend
            self.balance += actual_spend
            self.model.current_month_spend += actual_spend
            
        except Exception as e:
            # Fallback if prediction fails
            actual_spend = 0
        
        # Monthly payment (simplified: pay down some balance)
        payment = min(self.balance, self.balance * 0.1 + 50)  # Min payment
        self.balance -= payment
        
        # Default decision (monthly probability)
        try:
            base_default_prob = self.model.models["default"].predict_proba(X)[0, 1]
            # Adjust based on interest rate policy
            interest_adj = self.model.policy["interest_rate"] / 0.18  # baseline 18%
            monthly_default_prob = base_default_prob * interest_adj * 0.05  # Make it monthly
            
            # Higher balance increases default risk
            utilization = self.balance / current_limit if current_limit > 0 else 0
            utilization_adj = 1 + utilization * 2
            
            final_default_prob = monthly_default_prob * utilization_adj
            
            if self.random.random() < final_default_prob:
                self.active = False
                self.model.current_month_defaults += 1
                return
                
        except Exception:
            pass
        
        # Churn decision (monthly probability)
        try:
            base_churn_prob = self.model.models["churn"].predict_proba(X)[0, 1]
            # Lower rewards increase churn probability
            rewards_adj = 1.0 / self.model.policy["rewards_mult"]
            monthly_churn_prob = base_churn_prob * rewards_adj * 0.03  # Make it monthly
            
            if self.random.random() < monthly_churn_prob:
                self.active = False
                self.model.current_month_churns += 1
                return
                
        except Exception:
            pass


class CreditCardABM(Model):
    def __init__(self, customers: pd.DataFrame, policy: dict, months=24):
        super().__init__()
        self.schedule = RandomActivation(self)
        self.policy = policy
        self.months = months
        
        # Load ML models
        self.models = {}
        for name in ["spend", "default", "churn"]:
            model_path = f"models/{name}.joblib"
            if os.path.exists(model_path):
                self.models[name] = joblib.load(model_path)
            else:
                raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Create agents
        for uid, row in customers.iterrows():
            agent = CustomerAgent(uid, self, row)
            self.schedule.add(agent)
        
        # Initialize metrics tracking
        self.metrics = {
            "spend": [], 
            "defaults": [], 
            "churns": [], 
            "active": [],
            "avg_balance": [],
            "total_customers": len(customers)
        }
        
        # Current month counters
        self.current_month_spend = 0
        self.current_month_defaults = 0
        self.current_month_churns = 0

    def step(self):
        """Execute one month of simulation."""
        # Reset monthly counters
        self.current_month_spend = 0
        self.current_month_defaults = 0
        self.current_month_churns = 0
        
        # Count active agents before step
        active_agents = [a for a in self.schedule.agents if a.active]
        
        # Execute agent steps
        self.schedule.step()
        
        # Record metrics
        self.metrics["spend"].append(self.current_month_spend)
        self.metrics["defaults"].append(self.current_month_defaults)
        self.metrics["churns"].append(self.current_month_churns)
        self.metrics["active"].append(len([a for a in self.schedule.agents if a.active]))
        
        # Calculate average balance
        active_balances = [a.balance for a in self.schedule.agents if a.active]
        avg_balance = np.mean(active_balances) if active_balances else 0
        self.metrics["avg_balance"].append(avg_balance)

    def get_summary(self):
        """Get a summary of simulation results."""
        total_spend = sum(self.metrics["spend"])
        total_defaults = sum(self.metrics["defaults"])
        total_churns = sum(self.metrics["churns"])
        final_active = self.metrics["active"][-1] if self.metrics["active"] else 0
        
        return {
            "total_spend": total_spend,
            "total_defaults": total_defaults,
            "total_churns": total_churns,
            "final_active": final_active,
            "retention_rate": final_active / self.metrics["total_customers"] * 100
        }


def run_abm(customers: pd.DataFrame, policy: dict, months=24) -> pd.DataFrame:
    """Run agent-based model simulation and return metrics DataFrame."""
    
    print(f"Running ABM for {len(customers)} agents and {months} months", flush=True)
    
    model = CreditCardABM(customers, policy, months)
    
    for month in range(months):
        print(f"Month {month + 1}/{months}", flush=True)
        model.step()
    
    print("ABM simulation completed", flush=True)
    
    # Return results as DataFrame
    results_df = pd.DataFrame(model.metrics)
    
    # Add month index
    results_df["month"] = range(len(results_df))
    
    return results_df


if __name__ == "__main__":
    # Test the ABM with a small sample
    if os.path.exists("customers.parquet"):
        customers = pd.read_parquet("customers.parquet").head(100)
        
        policy = {
            "interest_rate": 0.18,
            "rewards_mult": 1.0,
            "credit_mult": 1.0
        }
        
        results = run_abm(customers, policy, months=6)
        print("\nTest Results:")
        print(results)
    else:
        print("customers.parquet not found. Run data_generation.py first.")




# """
# Mesa ABM: each CustomerAgent decides monthly spend, pays bill,
# may default or churn depending on policy variables and personal traits.
# """
# from mesa import Agent, Model
# from mesa.time import RandomActivation
# import numpy as np, pandas as pd, joblib


# class CustomerAgent(Agent):
#     def __init__(self, unique_id, model, row):
#         super().__init__(unique_id, model)
#         self.attr = row.to_dict()
#         self.balance = 0
#         self.active  = True

#     def step(self):
#         if not self.active:
#             return
#         X = pd.DataFrame([self.attr])
#         lim_factor = self.model.policy["credit_mult"]
#         self.attr["credit_limit"] *= lim_factor

#         # Predict spending
#         spend = self.model.models["spend"].predict(X)[0]
#         spend *= self.model.policy["rewards_mult"]      # more rewards → more spend
#         self.balance += min(spend, self.attr["credit_limit"] - self.balance)

#         # Default decision
#         base_default = self.model.models["default"].predict_proba(X)[0, 1]
#         interest_adj = self.model.policy["interest_rate"] / .18
#         if self.random.random() < base_default * interest_adj:
#             self.active = False
#             self.model.metrics["defaults"][-1] += 1

#         # Churn decision
#         base_churn = self.model.models["churn"].predict_proba(X)[0, 1]
#         if self.random.random() < base_churn * (1 / self.model.policy["rewards_mult"]):
#             self.active = False
#             self.model.metrics["churns"][-1] += 1


# class CreditCardABM(Model):
#     def __init__(self, customers: pd.DataFrame, policy: dict, months=24):
#         super().__init__()
#         self.schedule = RandomActivation(self)
#         self.policy   = policy
#         self.models   = {name: joblib.load(f"models/{name}.joblib")
#                          for name in ["spend", "default", "churn"]}
#         for uid, row in customers.iterrows():
#             self.schedule.add(CustomerAgent(uid, self, row))
#         self.metrics = {"spend": [], "defaults": [], "churns": [], "active": []}
#         self.months  = months

#     def step(self):
#         # snapshot before month
#         self.metrics["spend"].append(0)
#         self.metrics["defaults"].append(0)
#         self.metrics["churns"].append(0)
#         self.metrics["active"].append(sum(a.active for a in self.schedule.agents))
#         # simulate month
#         self.schedule.step()


# def run_abm(customers: pd.DataFrame, policy: dict, months=24) -> pd.DataFrame:
#     m = CreditCardABM(customers, policy, months)
#     print("Running ABM for", len(m.schedule.agents), "agents and", months, "months", flush=True)
#     for i in range(months):
#         print("Month", i+1, flush=True)
#         m.step()
#     print("Finished ABM run.", flush=True)
#     return pd.DataFrame(m.metrics)
