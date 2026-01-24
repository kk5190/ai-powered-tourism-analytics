import streamlit as st
import requests
import json
from PIL import Image
import io

# Setup
st.set_page_config(
    page_title="Tourism AI Assistant", 
    page_icon="🏛️", 
    layout="wide"
)

# API URL (Assuming localhost for demo)
API_URL = "http://localhost:8000"

# Header
st.title("🇮🇩 AI-Powered Indonesian Tourism")
st.markdown("Preserving Heritage & Enhancing Travel Experiences")

# Tabs
tab1, tab2 = st.tabs(["📷 Identify Heritage", "🗺️ Plan Trip"])

# --- TAB 1: Heritage Classification ---
with tab1:
    st.header("Heritage Structure Identification")
    st.write("Upload a photo of a historical monument or structure to identify it.")
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display image
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', width=400)
        
        if st.button("Identify Structure"):
            with st.spinner('Analyzing...'):
                try:
                    # Prepare file for API
                    img_byte_arr = io.BytesIO()
                    image.save(img_byte_arr, format=image.format)
                    img_byte_arr = img_byte_arr.getvalue()
                    
                    files = {'file': ("image.jpg", img_byte_arr, "image/jpeg")}
                    
                    # Call API
                    response = requests.post(f"{API_URL}/predict/classify", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        st.success(f"**Prediction:** {result['predicted_class']}")
                        st.info(f"**Confidence:** {result['confidence']:.2%}")
                    else:
                        st.error(f"Error: {response.text}")
                        
                except Exception as e:
                    st.error(f"Connection failed. Is the API running? Error: {e}")

# --- TAB 2: Recommender System ---
with tab2:
    st.header("Smart Trip Recommendations")
    st.write("Enter a destination you like, and we'll find similar places.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        place_name = st.text_input("I liked visiting...", value="Monumen Nasional")
        
    with col2:
        top_n = st.slider("Number of recommendations", 3, 10, 5)
    
    if st.button("Get Recommendations"):
        with st.spinner('Searching database...'):
            try:
                payload = {"place_name": place_name, "top_n": top_n}
                response = requests.post(f"{API_URL}/predict/recommend", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    recs = data['recommendations']
                    
                    st.subheader(f"Because you liked '{place_name}':")
                    
                    # Display as neat cards
                    for rec in recs:
                        with st.container():
                            c1, c2 = st.columns([1, 4])
                            with c1:
                                st.metric("Match", f"{rec['Similarity']:.2f}")
                            with c2:
                                st.markdown(f"### {rec['Place_Name']}")
                                st.caption(f"📍 {rec['City']} | 🏷️ {rec['Category']}")
                                st.write(f"Rating: ⭐ {rec['Rating']} | Price: Rp {rec['Price']:,}")
                            st.divider()
                else:
                    st.warning("We couldn't find that place. Try 'Kota Tua' or 'Candi Prambanan'.")
                    with st.expander("Technical Error Detail"):
                        st.write(response.text)
                        
            except Exception as e:
                st.error(f"Connection failed. Is the API running? Error: {e}")

# Footer
st.markdown("---")
st.markdown("Built with **FastAPI** & **EfficientNet** | Powered by Google Cloud")
