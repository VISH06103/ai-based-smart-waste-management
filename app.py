import os
import sys

# Add the repository root directory to sys.path to guarantee local modules are found
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
from PIL import Image
import io

# Safe import for local modules
try:
    from classifier import WasteClassifier
    from optimizer import optimize_collection_route
    from agent import WasteManagementAgent
except ImportError as e:
    st.error(f"⚠️ **Module Loading Error:** {e}")
    st.info("Ensure `classifier.py`, `optimizer.py`, and `agent.py` are present in the main root directory of your GitHub repository.")
    st.stop()

st.set_page_config(page_title="Smart Waste Ops Center", layout="wide")

# Fetch API Key from Streamlit Secrets or Sidebar Input
groq_key = st.secrets.get("GROQ_API_KEY", "")
if not groq_key:
    groq_key = st.sidebar.text_input("Enter Groq API Key:", type="password")

@st.cache_resource
def load_classifier():
    return WasteClassifier()

classifier = load_classifier()

st.title("♻️ Smart Waste Management System")

tab1, tab2, tab3 = st.tabs(["📸 Camera Inspection", "🗺️ Route Optimization", "🤖 Groq Agentic Ops"])

# --- TAB 1: CLASSIFICATION ---
with tab1:
    st.header("Waste Image Classification")
    uploaded_file = st.file_uploader("Upload waste image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        col1, col2 = st.columns(2)
        image = Image.open(uploaded_file)
        col1.image(image, caption="Uploaded Sample", use_container_width=True)
        
        if col1.button("Classify Waste"):
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='JPEG')
            res = classifier.classify(img_byte_arr.getvalue())
            
            col2.success(f"**Category:** {res['category']}")
            col2.info(f"**Confidence:** {res['confidence'] * 100:.2f}%")
            col2.write("Probability Breakdown:")
            col2.json(res["probabilities"])

# --- TAB 2: ROUTE OPTIMIZATION ---
with tab2:
    st.header("Priority Route Optimizer")
    
    mock_bins = [
        {"bin_id": "BIN-101", "lat": 12.9716, "lon": 77.5946, "fill_level": 85.0, "waste_type": "Organic"},
        {"bin_id": "BIN-102", "lat": 12.9750, "lon": 77.6000, "fill_level": 92.0, "waste_type": "Hazardous"},
        {"bin_id": "BIN-103", "lat": 12.9650, "lon": 77.5800, "fill_level": 40.0, "waste_type": "Plastic"},
        {"bin_id": "BIN-104", "lat": 12.9800, "lon": 77.6100, "fill_level": 78.0, "waste_type": "Recyclable"}
    ]
    
    st.dataframe(pd.DataFrame(mock_bins), use_container_width=True)
    
    if st.button("Calculate Priority Route"):
        route_data = optimize_collection_route((12.9700, 77.5900), mock_bins)
        st.success(f"Optimized Route Distance: **{route_data['total_distance_km']} km**")
        st.write(" **Sequence:** " + " ➔ ".join(["Depot"] + route_data["route_order"] + ["Depot"]))
        
        map_df = pd.DataFrame(route_data["detailed_route"])
        if not map_df.empty:
            st.map(map_df[["lat", "lon"]])

# --- TAB 3: GROQ AGENTIC AI ---
with tab3:
    st.header("Groq Llama-3 Operational Advisory")
    if st.button("Run AI Agent Assessment"):
        with st.spinner("Analyzing fleet telemetry with Groq..."):
            agent = WasteManagementAgent(api_key=groq_key)
            route_data = optimize_collection_route((12.9700, 77.5900), mock_bins)
            report = agent.analyze_fleet_status(mock_bins, route_data)
            st.markdown(report)
