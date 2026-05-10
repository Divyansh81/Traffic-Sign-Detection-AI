import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Set page configuration
st.set_page_config(page_title="Traffic Vision AI", page_icon="🏎️", layout="centered")

# Custom CSS for a sleek, dark/automotive look
st.markdown("""
    <style>
    /* Main background */
    .stApp {
        background-color: #0f172a;
    }
    
    /* Text styling */
    h1, h2, h3, p, span, div, label {
        color: #f8fafc !important;
    }
    
    /* Title styling */
    .title-text { 
        text-align: center; 
        color: #38bdf8 !important; 
        font-family: 'Arial Black', Impact, sans-serif; 
        letter-spacing: 2px;
        text-shadow: 0px 0px 15px rgba(56, 189, 248, 0.4);
    }
    
    .subtitle-text { 
        text-align: center; 
        color: #94a3b8 !important; 
        margin-bottom: 2rem; 
    }
    
    /* Sleek prediction card */
    .prediction-card {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        padding: 30px; 
        border-radius: 12px;
        box-shadow:  0px 10px 25px rgba(0,0,0,0.5);
        text-align: center; 
        border-left: 5px solid #10b981;
        border-top: 1px solid #334155;
        border-right: 1px solid #334155;
        border-bottom: 1px solid #334155;
    }
    
    .result-text { 
        color: #10b981 !important; 
        font-size: 3rem; 
        font-weight: bold; 
        margin: 0; 
        text-shadow: 0 0 10px rgba(16, 185, 129, 0.5);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('traffic_sign_classifier.h5')
    return model

with st.spinner("Initializing Traffic Vision Engine..."):
    model = load_model()

# Class Labels Dictionary
classes = { 
    0:'Speed limit (20km/h)', 1:'Speed limit (30km/h)', 2:'Speed limit (50km/h)', 
    3:'Speed limit (60km/h)', 4:'Speed limit (70km/h)', 5:'Speed limit (80km/h)', 
    6:'End of speed limit (80km/h)', 7:'Speed limit (100km/h)', 8:'Speed limit (120km/h)', 
    9:'No passing', 10:'No passing veh over 3.5 tons', 11:'Right-of-way at intersection', 
    12:'Priority road', 13:'Yield', 14:'Stop', 15:'No vehicles', 
    16:'Veh > 3.5 tons prohibited', 17:'No entry', 18:'General caution', 
    19:'Dangerous curve left', 20:'Dangerous curve right', 21:'Double curve', 
    22:'Bumpy road', 23:'Slippery road', 24:'Road narrows on the right', 
    25:'Road work', 26:'Traffic signals', 27:'Pedestrians', 28:'Children crossing', 
    29:'Bicycles crossing', 30:'Beware of ice/snow', 31:'Wild animals crossing', 
    32:'End speed + passing limits', 33:'Turn right ahead', 34:'Turn left ahead', 
    35:'Ahead only', 36:'Go straight or right', 37:'Go straight or left', 
    38:'Keep right', 39:'Keep left', 40:'Roundabout mandatory', 
    41:'End of no passing', 42:'End no passing veh > 3.5 tons' 
}

# UI Layout
st.markdown("<h1 class='title-text'>🏎️ TRAFFIC VISION AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Next-Gen Autonomous Sign Recognition System.</p>", unsafe_allow_html=True)

# Use Tabs for a different interactive feel
tab1, tab2 = st.tabs(["🚦 System Dashboard", "📖 Technical Specs"])

with tab1:
    st.markdown("### 📡 Visual Sensor Input")
    uploaded_file = st.file_uploader("Upload sign footage here:", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        
        # Display image centered
        st.write("---")
        colA, colB, colC = st.columns([1, 2, 1])
        with colB:
            st.image(image, caption='Target Acquired', use_container_width=True)
            
        # Processing
        img = image.resize((30, 30))
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array[:, :, ::-1]  # RGB to BGR
        img_array = img_array / 255.0  
        img_array = np.expand_dims(img_array, axis=0)
        
        with st.spinner("Processing visual data..."):
            predictions = model.predict(img_array)
            predicted_class_index = np.argmax(predictions, axis=1)[0]
            confidence = float(np.max(predictions))
            predicted_label = classes[predicted_class_index]
        
        st.write("---")
        st.markdown("### 🖥️ Scan Results")
        
        # Custom prediction card
        st.markdown(f"""
            <div class="prediction-card">
                <p style='color: #94a3b8 !important; font-size: 1.2rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;'>Identified Sign</p>
                <h2 class="result-text">{predicted_label}</h2>
            </div>
        """, unsafe_allow_html=True)
        
        st.write("")
        st.markdown(f"**System Confidence:** `{confidence:.2%}`")
        
        # Traffic light confidence meter
        if confidence > 0.85:
            st.progress(confidence)
            st.success("🟢 STATUS: GREEN. Recognition matched with high certainty.")
        elif confidence > 0.50:
            st.progress(confidence)
            st.warning("🟡 STATUS: YELLOW. Recognition acceptable but suboptimal.")
        else:
            st.progress(confidence)
            st.error("🔴 STATUS: RED. Low certainty. Human verification required.")
    else:
        st.info("Awaiting visual input... Please upload an image.")

with tab2:
    st.markdown("### ⚙️ CNN Engine Specifications")
    st.write("- **Model Architecture:** Sequential Convolutional Neural Network")
    st.write("- **Training Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)")
    st.write("- **Target Classes:** 43 Distinct Categories")
    st.write("- **Input Resolution:** 30x30 pixels (RGB to BGR conversion applied)")
    st.write("- **Optimization:** Adam Optimizer with Categorical Crossentropy")
    st.write("---")
    st.info("The system simulates the visual cortex processing of modern self-driving vehicles, classifying road signs in real-time to adjust vehicle behavior and ensure passenger safety.")
