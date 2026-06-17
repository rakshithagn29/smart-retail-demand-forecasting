import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

# Page config
st.set_page_config(
    page_title="Smart Retail Demand Forecasting",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Smart Retail Demand Forecasting System")
st.markdown("### Predict product demand & prevent stockouts using ML")

st.write("App is running!")

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, '..', 'models', 'final_model.pkl')
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data

@st.cache_data
def load_data():
    data_path = os.path.join(BASE_DIR, '..', 'data', 'df_cleaned.csv')
    df = pd.read_csv(data_path, parse_dates=['date'])
    return df

model_data = load_model()
model = model_data['model']
features = model_data['features']
le_family = model_data['le_family']
le_city = model_data['le_city']
le_state = model_data['le_state']
le_type = model_data['le_type']

df = load_data()

st.success("✅ Model and data loaded successfully!")

st.sidebar.header("🔍 Forecast Settings")

store_list = sorted(df['store_nbr'].unique())
family_list = sorted(df['family'].unique())

selected_store = st.sidebar.selectbox("Select Store Number", store_list)
selected_family = st.sidebar.selectbox("Select Product Family", family_list)
forecast_days = st.sidebar.slider("Forecast Horizon (days)", 7, 60, 30)



# Encode family/city/state/type for the selected filters (model needs these)
df['family_enc'] = le_family.transform(df['family'])
df['city_enc'] = le_city.transform(df['city'])
df['state_enc'] = le_state.transform(df['state'])
df['type_enc'] = le_type.transform(df['type'])

filtered_df = df[(df['store_nbr'] == selected_store) & 
                  (df['family'] == selected_family)].sort_values('date')

st.subheader(f"📊 Historical Sales: Store {selected_store} - {selected_family}")

fig_hist = px.line(filtered_df, x='date', y='sales', 
                    title=f'Sales History - Store {selected_store} ({selected_family})')
fig_hist.update_traces(line_color='#1f77b4')
st.plotly_chart(fig_hist, width='stretch')
st.subheader(f"🔮 Demand Forecast - Next {forecast_days} Days")

# Get last row as template for future features
last_row = filtered_df.iloc[-1:].copy()
last_date = filtered_df['date'].max()

future_predictions = []

for i in range(1, forecast_days + 1):
    future_date = last_date + pd.Timedelta(days=i)
    
    new_row = last_row.copy()
    new_row['date'] = future_date
    new_row['year'] = future_date.year
    new_row['month'] = future_date.month
    new_row['day'] = future_date.day
    new_row['day_of_week'] = future_date.dayofweek
    new_row['week_of_year'] = future_date.isocalendar().week
    new_row['quarter'] = future_date.quarter
    new_row['is_weekend'] = 1 if future_date.dayofweek >= 5 else 0
    
    # Use rolling average of last known sales as lag proxy
    recent_sales = filtered_df['sales'].tail(30).mean()
    new_row['sales_lag_7'] = recent_sales
    new_row['sales_lag_14'] = recent_sales
    new_row['sales_lag_30'] = recent_sales
    new_row['sales_rolling_7'] = recent_sales
    new_row['sales_rolling_30'] = recent_sales
    
    X_future = new_row[features]
    pred = model.predict(X_future)[0]
    pred = max(pred, 0)
    
    future_predictions.append({'date': future_date, 'predicted_sales': pred})

future_df = pd.DataFrame(future_predictions)

fig_forecast = px.line(future_df, x='date', y='predicted_sales',
                        title=f'Forecasted Demand - Next {forecast_days} Days')
fig_forecast.update_traces(line_color='#ff7f0e')
st.plotly_chart(fig_forecast, use_container_width=True)
st.subheader("📈 Combined View: History + Forecast")

fig_combined = go.Figure()

fig_combined.add_trace(go.Scatter(
    x=filtered_df['date'].tail(60), 
    y=filtered_df['sales'].tail(60),
    mode='lines', name='Historical Sales', line=dict(color='#1f77b4')
))

fig_combined.add_trace(go.Scatter(
    x=future_df['date'], 
    y=future_df['predicted_sales'],
    mode='lines', name='Forecasted Sales', line=dict(color='#ff7f0e', dash='dash')
))

fig_combined.update_layout(title='Sales History vs Forecast', height=450)
st.plotly_chart(fig_combined, use_container_width=True)
st.subheader("⚠️ Stockout Risk Alert")

avg_forecast = future_df['predicted_sales'].mean()
recent_avg = filtered_df['sales'].tail(30).mean()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Avg Forecasted Demand", f"{avg_forecast:.1f} units/day")

with col2:
    st.metric("Recent Avg Sales", f"{recent_avg:.1f} units/day")

with col3:
    change = ((avg_forecast - recent_avg) / recent_avg) * 100 if recent_avg > 0 else 0
    st.metric("Demand Change", f"{change:.1f}%", delta=f"{change:.1f}%")

if change > 20:
    st.warning("📈 Demand expected to rise significantly — consider increasing stock!")
elif change < -20:
    st.info("📉 Demand expected to drop — avoid overstocking.")
else:
    st.success("✅ Demand expected to remain stable.")
    st.subheader("📋 Forecast Data Table")
st.dataframe(future_df, use_container_width=True)

csv = future_df.to_csv(index=False)
st.download_button(
    label="📥 Download Forecast as CSV",
    data=csv,
    file_name=f'forecast_store{selected_store}_{selected_family}.csv',
    mime='text/csv'
)