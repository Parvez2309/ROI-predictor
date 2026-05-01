import numpy as np
import pandas as pd
import streamlit as st
import joblib
from PIL import Image
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler
import seaborn as sns

st.set_page_config(
    page_title="AdSmart: Sales Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_data():
    df = pd.read_csv("advertising.csv")
    return df

df = load_data()

X = df[["TV", "radio", "newspaper"]]
Y = df["sales"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

@st.cache_resource
def train_model():
    model = LinearRegression()
    model.fit(X_scaled, Y)
    joblib.dump(model, 'project.joblib')
    return model

model = train_model()

st.title("🚀 AdSmart: Advertising ROI Predictor")
st.markdown("### Optimize your marketing budget for maximum sales impact")

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3281/3281289.png", width=120)
    st.header("Investment Controls")
    
    st.subheader("Enter Budget (in ₹1000):")
    TV = st.number_input("TV Ads", min_value=0, step=10, value=100, format="%d")
    radio = st.number_input("Radio Ads", min_value=0, step=10, value=50, format="%d")
    newspaper = st.number_input("Newspaper Ads", min_value=0, step=10, value=20, format="%d")
    
    predict_btn = st.button("Predict Sales Impact", type="primary")

if predict_btn:
    if TV == 0 and radio == 0 and newspaper == 0:
        st.warning("Please allocate budget to at least one channel")
    else:
        try:
            input_data = pd.DataFrame([[TV, radio, newspaper]], columns=["TV", "radio", "newspaper"])
            input_scaled = scaler.transform(input_data)
            prediction = model.predict(input_scaled)[0]
            predicted_sales = round(prediction, 2)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Predicted Sales Revenue", f"₹{predicted_sales:.2f}K", 
                         help="Estimated sales based on your advertising budget")
                
                spending = [TV, radio, newspaper]
                labels = ["TV", "Radio", "Newspaper"]
                
                fig = px.pie(
                    names=labels,
                    values=spending,
                    color=labels,
                    color_discrete_sequence=['#636EFA', '#EF553B', '#00CC96'],
                    hole=0.5,
                    title="Budget Allocation"
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                max_sales = df['sales'].max() + 5
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=predicted_sales,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Sales Performance"},
                    number={'prefix': "₹", 'suffix': "K"},
                    gauge={
                        'axis': {'range': [0, max_sales]},
                        'bar': {'color': '#636EFA'},
                        'steps': [
                            {'range': [0, max_sales*0.4], 'color': '#FF4B4B'},   
                            {'range': [max_sales*0.4, max_sales*0.8], 'color': '#FECB52'},
                            {'range': [max_sales*0.8, max_sales], 'color': '#00CC96'}
                        ],
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Advertising Channel Effectiveness")
            tab1, tab2, tab3 = st.tabs(["TV Ads", "Radio Ads", "Newspaper Ads"])
            
            with tab1:
                fig = px.scatter(df, x="TV", y="sales", trendline="lowess")
                fig.update_layout(title="TV Advertising Impact", xaxis_title="TV Budget (₹1000)", yaxis_title="Sales (₹1000)")
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                fig = px.scatter(df, x="radio", y="sales", trendline="lowess")
                fig.update_layout(title="Radio Advertising Impact", xaxis_title="Radio Budget (₹1000)", yaxis_title="Sales (₹1000)")
                st.plotly_chart(fig, use_container_width=True)
            
            with tab3:
                fig = px.scatter(df, x="newspaper", y="sales", trendline="lowess")
                fig.update_layout(title="Newspaper Advertising Impact", xaxis_title="Newspaper Budget (₹1000)", yaxis_title="Sales (₹1000)")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Channel Correlation Analysis")
            fig = px.scatter_3d(
                df, x="TV", y="radio", z="newspaper", color="sales",
                size="sales", opacity=0.7, title="3D Budget Impact Visualization"
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Marketing Channel Correlations")
            correlation = df.corr()
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

with st.expander("View Raw Marketing Data"):
    st.dataframe(df.style.background_gradient(cmap='Blues'), height=300)

st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 10px;">
    <p>📊 AdSmart Analytics • Powered by Fusion Flicks</p>
</div>
""", unsafe_allow_html=True)