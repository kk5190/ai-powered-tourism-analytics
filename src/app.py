import streamlit as st
import requests
from PIL import Image
import io

# Setup
st.set_page_config(
    page_title="Tourism AI Assistant", 
    page_icon="🏛️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# API URL
API_URL = "http://localhost:8000"

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2060/2060250.png", width=100)
    st.title("Settings")
    
    st.markdown("### 🛠️ Configuration")
    api_status = "🟢 Online" # In real app, ping the API
    st.caption(f"API Status: {api_status}")
    
    st.divider()
    st.markdown("### ℹ️ About")
    st.markdown(
        """
        **AI-Powered Tourism**
        
        This app uses **Computer Vision** (EfficientNet) to identify heritage sites and **Collaborative Filtering** to recommend new destinations.
        """
    )

# --- MAIN PAGE ---
st.title("🇮🇩 AI-Powered Indonesian Tourism")
st.markdown("### Preserving Heritage & Enhancing Travel Experiences")
st.markdown("---")

# Tabs with Icons
tab1, tab2 = st.tabs(["📷 Identify Heritage", "🗺️ Plan Trip"])

# --- TAB 1: Heritage Classification ---
with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Photo")
        st.info("Upload a photo of a historical monument to detect what it is.")
        uploaded_file = st.file_uploader("Formarts: JPG, PNG", type=["jpg", "jpeg", "png"])
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption='Your Upload', use_column_width=True)

    with col2:
        st.subheader("Analysis Result")
        
        if uploaded_file:
            if st.button("🔍 Identify Structure", type="primary", use_container_width=True):
                with st.spinner('Analyzing pixels...'):
                    try:
                        # Prepare file
                        img_byte_arr = io.BytesIO()
                        image.save(img_byte_arr, format=image.format)
                        img_byte_arr = img_byte_arr.getvalue()
                        files = {'file': ("image.jpg", img_byte_arr, "image/jpeg")}
                        
                        # Call API
                        response = requests.post(f"{API_URL}/predict/classify", files=files)
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            # Result Card
                            st.success("Structure Identified!")
                            st.markdown(f"## {result['predicted_class']}")
                            
                            # Confidence Bar
                            conf = result['confidence']
                            st.progress(conf, text=f"Confidence: {conf:.1%}")
                            
                            # Extra info placeholder
                            st.info("💡 Fun Fact: This is a popular destination in Indonesia.")
                            
                        else:
                            st.error(f"Error: {response.text}")
                            
                    except Exception as e:
                        st.error(f"Connection failed: {e}")
        else:
            st.warning("👈 Please upload an image to start.")

# --- TAB 2: Recommender System ---
with tab2:
    st.subheader("Discover New Places")
    
    # Initialize session state for place_name if not exists
    if 'place_name' not in st.session_state:
        st.session_state.place_name = "Monumen Nasional"

    def set_place(name):
        st.session_state.place_name = name
    
    col_input, col_settings = st.columns([3, 1])
    
    with col_input:
        # Text Input linked to session state
        place_name = st.text_input("📍 I enjoyed visiting...", key="place_name")
        
        # Quick Chips with Valid Names from Dataset
        st.caption("Try these popular spots:")
        c1, c2, c3, c4 = st.columns(4)
        
        c1.button("Monas", on_click=set_place, args=("Monumen Nasional",))
        c2.button("Borobudur", on_click=set_place, args=("Candi Borobudur",))
        c3.button("Kota Tua", on_click=set_place, args=("Kota Tua",))
        c4.button("Prambanan", on_click=set_place, args=("Candi Prambanan",))

    with col_settings:
        top_n = st.slider("Recommendations", 3, 10, 5)

    st.markdown("###")
    
    if st.button("✨ Get Recommendations", type="primary", use_container_width=True):
        target_place = st.session_state.place_name
        if not target_place:
            st.error("Please enter a place name.")
        else:
            with st.spinner(f'Finding places similar to {target_place}...'):
                try:
                    payload = {"place_name": target_place, "top_n": top_n}
                    response = requests.post(f"{API_URL}/predict/recommend", json=payload)
                    
                    if response.status_code == 200:
                        data = response.json()
                        recs = data['recommendations']
                        
                        st.markdown(f"### top picks for you:")
                        
                        # Display as Grid
                        cols = st.columns(3) # 3 items per row
                        
                        for i, rec in enumerate(recs):
                            with cols[i % 3]:
                                with st.container(border=True):
                                    st.markdown(f"#### {rec['Place_Name']}")
                                    st.caption(f"📍 {rec['City']}")
                                    st.divider()
                                    st.write(f"🏷️ **{rec['Category']}**")
                                    st.write(f"💰 Rp {rec['Price']:,}")
                                    st.write(f"⭐ {rec['Rating']}")
                                    st.progress(rec['Similarity'], text="Match Score")
                    else:
                        st.error(f"Could not find '{target_place}'. Check spelling.")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using FastAPI, TensorFlow & Streamlit")
