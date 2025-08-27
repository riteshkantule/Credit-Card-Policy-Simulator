
"""
Streamlit Dashboard for Credit Card Policy Simulation
Optimized for fast performance with caching and improved UI.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os

from data_generation import synthesize_customers
from simulation import baseline_vs_scenario

# Page configuration
st.set_page_config(
    page_title="Credit Card Policy Simulator",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stSelectbox > div > div > select {
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">💳 Credit Card Policy Simulator</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar configuration
st.sidebar.header("🎛️ Simulation Controls")

# Load customers with caching
@st.cache_data
def load_customers(n=2000):
    """Load customer data with caching for performance."""
    if os.path.exists("customers.parquet"):
        df = pd.read_parquet("customers.parquet")
        if len(df) >= n:
            return df.sample(n, random_state=42).reset_index(drop=True)
        else:
            return df
    else:
        # Generate new data if file doesn't exist
        return synthesize_customers(n, use_ctgan=False)

# Simulation parameters
with st.sidebar:
    st.subheader("📊 Simulation Parameters")
    
    # Customer count selection
    customer_options = [500, 1000, 2000, 5000]
    n_customers = st.selectbox(
        "Number of Customers", 
        customer_options, 
        index=1,  # Default to 1000
        help="More customers = longer simulation time"
    )
    
    months = st.slider(
        "Months to simulate", 
        min_value=3, 
        max_value=36, 
        value=12, 
        step=3,
        help="Simulation duration in months"
    )
    
    st.subheader("🎯 Policy Levers")
    
    interest_rate = st.slider(
        "Interest Rate (%)", 
        min_value=5.0, 
        max_value=35.0, 
        value=18.0, 
        step=0.5,
        help="Annual interest rate charged to customers"
    ) / 100
    
    rewards_mult = st.slider(
        "Rewards Multiplier ×", 
        min_value=0.1, 
        max_value=3.0, 
        value=1.0, 
        step=0.1,
        help="Higher rewards encourage more spending"
    )
    
    credit_mult = st.slider(
        "Credit Limit Factor ×", 
        min_value=0.5, 
        max_value=2.0, 
        value=1.0, 
        step=0.1,
        help="Multiplier for customer credit limits"
    )
    
    # Simulation button
    run_simulation = st.button("🚀 Run Simulation", type="primary")

# Load customer data
with st.spinner("Loading customer data..."):
    customers = load_customers(n_customers)

# Display customer summary
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Customers", f"{len(customers):,}")
with col2:
    avg_income = customers["annual_income"].mean()
    st.metric("Avg Annual Income", f"${avg_income:,.0f}")
with col3:
    avg_limit = customers["credit_limit"].mean()
    st.metric("Avg Credit Limit", f"${avg_limit:,.0f}")
with col4:
    avg_fico = customers["fico_score"].mean()
    st.metric("Avg FICO Score", f"{avg_fico:.0f}")

# Run simulation
if run_simulation or "results" not in st.session_state:
    with st.spinner("Running simulation... This may take a moment."):
        start_time = time.time()
        
        # Define policy changes
        policy_delta = {
            "interest": interest_rate,
            "rewards": rewards_mult,
            "credit_mult": credit_mult
        }
        
        # Run simulation
        try:
            results = baseline_vs_scenario(customers, months, policy_delta)
            st.session_state["results"] = results
            st.session_state["simulation_time"] = time.time() - start_time
            
            st.success(f"✅ Simulation completed in {st.session_state['simulation_time']:.1f} seconds")
            
        except Exception as e:
            st.error(f"❌ Simulation failed: {str(e)}")
            st.stop()

# Display results if available
if "results" in st.session_state:
    df = st.session_state["results"]
    
    # Summary metrics
    st.subheader("📈 Summary Metrics")
    
    baseline_data = df[df["scenario"] == "Baseline"]
    scenario_data = df[df["scenario"] == "Scenario"]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        baseline_spend = baseline_data["spend"].sum()
        scenario_spend = scenario_data["spend"].sum()
        spend_change = ((scenario_spend - baseline_spend) / baseline_spend * 100) if baseline_spend > 0 else 0
        st.metric(
            "Total Spend", 
            f"${scenario_spend:,.0f}",
            f"{spend_change:+.1f}%"
        )
    
    with col2:
        baseline_defaults = baseline_data["defaults"].sum()
        scenario_defaults = scenario_data["defaults"].sum()
        default_change = scenario_defaults - baseline_defaults
        st.metric(
            "Total Defaults", 
            f"{scenario_defaults:,}",
            f"{default_change:+.0f}"
        )
    
    with col3:
        baseline_churns = baseline_data["churns"].sum()
        scenario_churns = scenario_data["churns"].sum()
        churn_change = scenario_churns - baseline_churns
        st.metric(
            "Total Churns", 
            f"{scenario_churns:,}",
            f"{churn_change:+.0f}"
        )
    
    with col4:
        final_active_baseline = baseline_data["active"].iloc[-1]
        final_active_scenario = scenario_data["active"].iloc[-1]
        retention_scenario = (final_active_scenario / len(customers)) * 100
        retention_baseline = (final_active_baseline / len(customers)) * 100
        retention_change = retention_scenario - retention_baseline
        st.metric(
            "Retention Rate", 
            f"{retention_scenario:.1f}%",
            f"{retention_change:+.1f}%"
        )

    # Charts
    st.subheader("📊 Detailed Analysis")
    
    # Create tabs for different metrics
    tab1, tab2, tab3, tab4 = st.tabs(["💰 Spend", "⚠️ Defaults", "👋 Churns", "👥 Active Customers"])
    
    with tab1:
        fig = px.line(
            df, 
            x="month", 
            y="spend", 
            color="scenario",
            title="Monthly Spending Comparison",
            labels={"month": "Month", "spend": "Monthly Spend ($)"},
            line_shape="spline"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = px.line(
            df, 
            x="month", 
            y="defaults", 
            color="scenario",
            title="Monthly Defaults Comparison",
            labels={"month": "Month", "defaults": "Monthly Defaults"},
            line_shape="spline"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        fig = px.line(
            df, 
            x="month", 
            y="churns", 
            color="scenario",
            title="Monthly Churns Comparison",
            labels={"month": "Month", "churns": "Monthly Churns"},
            line_shape="spline"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        fig = px.line(
            df, 
            x="month", 
            y="active", 
            color="scenario",
            title="Active Customers Over Time",
            labels={"month": "Month", "active": "Active Customers"},
            line_shape="spline"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # Data export
    st.subheader("📥 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="📊 Download Results CSV",
            data=csv,
            file_name=f"simulation_results_{months}months.csv",
            mime="text/csv"
        )
    
    with col2:
        # Summary statistics
        summary = df.groupby("scenario").agg({
            "spend": ["sum", "mean"],
            "defaults": "sum",
            "churns": "sum",
            "active": "last"
        }).round(2)
        
        summary_csv = summary.to_csv()
        st.download_button(
            label="📈 Download Summary CSV",
            data=summary_csv,
            file_name=f"simulation_summary_{months}months.csv",
            mime="text/csv"
        )

    # Raw data viewer (optional)
    with st.expander("🔍 View Raw Simulation Data"):
        st.dataframe(df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        💳 Credit Card Policy Simulator | Built with Streamlit, Mesa, and scikit-learn
    </div>
    """, 
    unsafe_allow_html=True
)





















# """
# # Ultra-lightweight Credit Card Policy Simulator
# # HUGGING FACE OPTIMIZED - Instant startup version
# # """
# import streamlit as st
# import pandas as pd
# import numpy as np
# import plotly.express as px
# import os

# # Configure for Hugging Face
# st.set_page_config(
#     page_title="Credit Card Policy Simulator",
#     page_icon="💳",
#     layout="wide"
# )

# # Title
# st.markdown('<h1 style="text-align: center;">💳 Credit Card Policy Simulator</h1>', unsafe_allow_html=True)
# st.markdown("*Lightweight demo version - Optimized for Hugging Face Spaces*")
# st.markdown("---")

# # Quick status check
# st.sidebar.header("🚀 Quick Demo")
# st.sidebar.success("✅ App loaded successfully!")

# # Check what files we have
# files_available = {
#     "customers.parquet": os.path.exists("customers.parquet"),
#     "models folder": os.path.exists("models"),
#     "spend model": os.path.exists("models/spend.joblib"),
#     "default model": os.path.exists("models/default.joblib"), 
#     "churn model": os.path.exists("models/churn.joblib")
# }

# # Show file status
# st.subheader("📁 File Status Check")
# col1, col2 = st.columns(2)

# for i, (file_name, exists) in enumerate(files_available.items()):
#     with col1 if i % 2 == 0 else col2:
#         status = "✅ Found" if exists else "❌ Missing"
#         st.write(f"**{file_name}**: {status}")

# # Simple demo simulation (no ML models needed)
# st.subheader("🎯 Policy Impact Demo")

# col1, col2 = st.columns(2)

# with col1:
#     st.write("**Baseline Scenario:**")
#     interest_rate = st.slider("Interest Rate (%)", 5.0, 25.0, 18.0, 1.0)
#     rewards_mult = st.slider("Rewards Multiplier", 0.5, 2.0, 1.0, 0.1)
#     credit_mult = st.slider("Credit Limit Factor", 0.8, 1.5, 1.0, 0.1)

# with col2:
#     st.write("**Quick Impact Estimation:**")
    
#     # Simple mathematical approximations (no ML needed)
#     base_spend = 1000  # Base monthly spend
#     estimated_spend = base_spend * rewards_mult * credit_mult
    
#     # Simple risk calculations
#     default_risk = max(0.02, min(0.20, (interest_rate - 10) * 0.01))
#     churn_risk = max(0.05, min(0.25, 0.15 / rewards_mult))
    
#     st.metric("Est. Monthly Spend", f"${estimated_spend:.0f}")
#     st.metric("Est. Default Rate", f"{default_risk:.1%}")
#     st.metric("Est. Churn Rate", f"{churn_risk:.1%}")

# # Generate simple demo data if customer data exists
# if files_available["customers.parquet"]:
#     try:
#         with st.spinner("Loading customer data..."):
#             customers = pd.read_parquet("customers.parquet")
            
#         st.subheader("👥 Customer Portfolio Overview")
        
#         col1, col2, col3, col4 = st.columns(4)
#         with col1:
#             st.metric("Total Customers", f"{len(customers):,}")
#         with col2:
#             avg_income = customers["annual_income"].mean()
#             st.metric("Avg Income", f"${avg_income:,.0f}")
#         with col3:
#             avg_limit = customers["credit_limit"].mean()
#             st.metric("Avg Credit Limit", f"${avg_limit:,.0f}")
#         with col4:
#             avg_fico = customers["fico_score"].mean()
#             st.metric("Avg FICO", f"{avg_fico:.0f}")
            
#         # Simple visualization
#         st.subheader("📊 Customer Distribution")
        
#         fig = px.histogram(customers.head(1000), x="fico_score", 
#                           title="FICO Score Distribution (Sample)",
#                           nbins=30)
#         st.plotly_chart(fig, use_container_width=True)
        
#     except Exception as e:
#         st.error(f"Error loading customer data: {e}")
        
# else:
#     # Generate fake demo data
#     st.subheader("📊 Demo Data Visualization")
    
#     np.random.seed(42)
#     demo_data = pd.DataFrame({
#         'month': range(1, 13),
#         'baseline_spend': np.random.normal(100000, 10000, 12),
#         'scenario_spend': np.random.normal(110000, 12000, 12),
#         'defaults': np.random.poisson(50, 12),
#         'churns': np.random.poisson(30, 12)
#     })
    
#     # Demo chart
#     fig = px.line(demo_data, x='month', y=['baseline_spend', 'scenario_spend'],
#                   title="Demo: Monthly Spending Comparison")
#     st.plotly_chart(fig, use_container_width=True)

# # Full simulation section
# st.subheader("🔬 Full Simulation")

# if all([files_available["customers.parquet"], 
#         files_available["spend model"], 
#         files_available["default model"], 
#         files_available["churn model"]]):
    
#     st.success("✅ All required files found! Full simulation available.")
    
#     if st.button("🚀 Run Full Simulation (Advanced)", type="primary"):
#         st.warning("⚠️ This feature requires the full ML pipeline and may take several minutes.")
#         st.info("💡 For now, use the quick demo above. Full simulation coming soon!")
        
# else:
#     st.warning("⚠️ Missing required files for full simulation.")
#     st.info("📁 This demo version shows the interface. Upload all model files for full functionality.")

# # Instructions
# st.subheader("💡 How This Works")

# with st.expander("🔍 About This Simulator"):
#     st.write("""
#     **This Credit Card Policy Simulator demonstrates:**
    
#     1. **Policy Testing**: Adjust interest rates, rewards, and credit limits
#     2. **Impact Analysis**: See how changes affect customer behavior
#     3. **Risk Assessment**: Monitor defaults and churn rates
#     4. **Data Visualization**: Interactive charts and metrics
    
#     **Technology Stack:**
#     - **Frontend**: Streamlit (this interface)
#     - **Backend**: Python with scikit-learn
#     - **Modeling**: Agent-based simulation with Mesa
#     - **Data**: Synthetic customer profiles
    
#     **Note**: This is a lightweight demo version optimized for Hugging Face Spaces.
#     The full version includes ML model training and complex agent-based simulations.
#     """)

# # Footer
# st.markdown("---")
# st.markdown("💳 **Credit Card Policy Simulator** | Lightweight Demo Version")
# st.markdown("🚀 Deployed on Hugging Face Spaces | Built with Streamlit")




















# import streamlit as st, pandas as pd, plotly.express as px
# from data_generation import synthesize_customers
# from simulation import baseline_vs_scenario

# st.set_page_config(layout="wide", page_title="Credit-Card Policy Simulator")

# @st.cache_data
# def load_customers(n=1000):
#     return synthesize_customers(n, use_ctgan=False)    # quick load

# customers = load_customers()

# # Sidebar controls
# st.sidebar.header("Policy Levers")
# months  = st.sidebar.slider("Months to simulate", 6, 60, 24, 6)
# Δrate   = st.sidebar.slider("Interest-Rate (%)", 5.0, 35.0, 18.0, 0.5) / 100
# Δrew    = st.sidebar.slider("Rewards Multiplier ×", 0.1, 3.0, 1.0, 0.1)
# Δlimit  = st.sidebar.slider("Credit-Limit Factor ×", 0.1, 2.0, 1.0, 0.1)

# run_btn = st.sidebar.button("Run Simulation")

# if run_btn or "results" not in st.session_state:
#     st.session_state["results"] = baseline_vs_scenario(
#         customers, months,
#         policy_delta={"interest": Δrate,
#                       "rewards": Δrew,
#                       "credit_mult": Δlimit}
#     )

# df = st.session_state["results"]
# kpi_cols = ["spend", "defaults", "churns", "active"]

# tabs = st.tabs([k.upper() for k in kpi_cols])
# for metric, tab in zip(kpi_cols, tabs):
#     with tab:
#         fig = px.line(df, y=metric, x=df.index, color="scenario",
#                       title=f"{metric.capitalize()} over Time",
#                       labels={"index": "Month", metric: metric.capitalize()})
#         st.plotly_chart(fig, use_container_width=True)
