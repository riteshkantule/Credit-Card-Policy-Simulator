"""
Generate a synthetic credit-card customer + transaction dataset.
Fixed for SDV 1.25+ API and improved robustness.
"""
import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
rng = np.random.default_rng(42)


def _raw_customers(n=5_000) -> pd.DataFrame:
    """Seed a minimal real-looking table for CTGAN to learn distributions."""
    gender = rng.choice(["M", "F"], n)
    age = rng.integers(21, 75, n)
    income = rng.normal(75_000, 25_000, n).clip(15_000, 250_000)
    limit = income * rng.uniform(0.15, 0.6, n)
    score = rng.integers(580, 820, n)
    
    df = pd.DataFrame({
        "gender": gender, 
        "age": age.astype(int), 
        "annual_income": income.round().astype(int),
        "credit_limit": limit.round().astype(int), 
        "fico_score": score.astype(int)
    })
    return df


def synthesize_customers(n=100_000, use_ctgan=True) -> pd.DataFrame:
    # Handle both large and small n values
    seed_size = min(n, 5000)
    seed = _raw_customers(seed_size)
    
    if not use_ctgan:
        if len(seed) >= n:
            return seed.sample(n, replace=False).reset_index(drop=True)
        
        # Repeat and sample for larger n
        repeats = (n // len(seed)) + 1
        expanded = pd.concat([seed] * repeats, ignore_index=True)
        result = expanded.sample(n, replace=False).reset_index(drop=True)
        result["customer_id"] = range(1, n + 1)
        return result
    
    # Use CTGAN for larger, more diverse datasets
    try:
        from sdv.single_table import CTGANSynthesizer
        from sdv.metadata import SingleTableMetadata
        
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(data=seed)
        
        # Configure CTGAN for faster training in development
        model = CTGANSynthesizer(
            metadata, 
            epochs=100,  # Reduced from 300 for faster generation
            batch_size=500,
            verbose=False
        )
        
        model.fit(seed)
        synth = model.sample(num_rows=n)
        synth["customer_id"] = range(1, n + 1)
        
        # Ensure data types are correct
        for col in ["age", "annual_income", "credit_limit", "fico_score"]:
            if col in synth.columns:
                synth[col] = synth[col].round().astype(int)
                
        return synth
        
    except ImportError:
        print("Warning: SDV not available, using fallback method")
        return synthesize_customers(n, use_ctgan=False)


if __name__ == "__main__":
    print("Generating synthetic customers...")
    synth = synthesize_customers(n=10000, use_ctgan=False)  # Fast for development
    synth.to_parquet("customers.parquet", index=False)
    print(f"Synthetic customer file written: customers.parquet")
    print(f"Generated {len(synth)} customers")
    print(f"Sample data:\n{synth.head()}")








# import numpy as np
# import pandas as pd
# from faker import Faker

# from sdv.single_table import CTGANSynthesizer
# from sdv.metadata import SingleTableMetadata


# fake = Faker()
# rng  = np.random.default_rng(42)

# def _raw_customers(n=5000):
#     gender  = rng.choice(["M", "F"],  n)
#     age     = rng.integers(21, 75, n)
#     income  = rng.normal(75000, 25000, n).clip(15000, 250000)
#     limit   = income * rng.uniform(0.15, 0.6, n)
#     score   = rng.integers(580, 820, n)
#     df = pd.DataFrame({
#         "gender": gender, "age": age, "annual_income": income.round(),
#         "credit_limit": limit.round(), "fico_score": score
#     })
#     return df

# def synthesize_customers(n=100000, use_ctgan=True):
#     seed = _raw_customers(n=min(n, 5000))  # handles small n correctly

#     if not use_ctgan:
#         if len(seed) >= n:
#             return seed.sample(n).reset_index(drop=True)
#         return pd.concat([seed] * (n // len(seed)), ignore_index=True).sample(n)

#     metadata = SingleTableMetadata()
#     metadata.detect_from_dataframe(data=seed)
#     model = CTGANSynthesizer(metadata)
#     model.fit(seed)
#     synth = model.sample(num_rows=n)
#     synth["customer_id"] = range(1, n + 1)
#     return synth


# if __name__ == "__main__":
#     synth = synthesize_customers()
#     synth.to_parquet("customers.parquet")
#     print("Synthetic customer file written: customers.parquet")



# """
# Generate a synthetic credit-card customer + transaction dataset.
# """
# import numpy as np, pandas as pd
# from faker import Faker
# from sdv.single_table import CTGANSynthesizer



# fake = Faker()
# rng  = np.random.default_rng(42)


# def _raw_customers(n=5_000) -> pd.DataFrame:
#     """Seed a minimal real-looking table for CTGAN to learn distributions."""
#     gender  = rng.choice(["M", "F"],  n)
#     age     = rng.integers(21, 75, n)
#     income  = rng.normal(75_000, 25_000, n).clip(15_000, 250_000)
#     limit   = income * rng.uniform(0.15, 0.6, n)
#     score   = rng.integers(580, 820, n)
#     df = pd.DataFrame({
#         "gender": gender, "age": age, "annual_income": income.round(),
#         "credit_limit": limit.round(), "fico_score": score
#     })
#     return df


# def synthesize_customers(n=100_000, use_ctgan=True) -> pd.DataFrame:
#     seed = _raw_customers()           # 5 000 real-looking rows
#     if not use_ctgan:
#         return pd.concat([seed] * (n // len(seed)), ignore_index=True).sample(n)  # fallback
#     model = CTGAN(epochs=300, cuda=False)
#     model.fit(seed)
#     synth = model.sample(n)
#     synth["customer_id"] = range(1, n + 1)
#     return synth


# if __name__ == "__main__":
#     synth = synthesize_customers()
#     synth.to_parquet("customers.parquet")
#     print("Synthetic customer file written: customers.parquet")
