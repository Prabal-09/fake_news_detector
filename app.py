import streamlit as st
import pickle
import re
import base64

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
model = pickle.load(open("model/model.pkl", "rb"))

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    return text.lower()

# ---------------- DARK MODE (DEFAULT) ----------------
def set_dark_mode():
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #121212;
            color: #f5f5f5;
        }

        section.main > div {
            background: #1e1e1e;
            border-radius: 16px;
            padding: 2rem;
            box-shadow: 0 6px 20px rgba(0,0,0,0.4);
        }

        textarea {
            background-color: #2a2a2a !important;
            color: #ffffff !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------------- IMAGE BACKGROUND (BLUR + GLASS) ----------------
def set_image_background(image_path, text_color="#000000"):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .stApp::before {{
            content: "";
            position: fixed;
            inset: 0;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            background-color: rgba(0, 0, 0, 0.45);
            z-index: 0;
        }}

        section.main > div {{
            background: rgba(255, 255, 255, 0.85);
            color: {text_color};
            border-radius: 16px;
            padding: 2rem;
            box-shadow: 0 8px 32px rgba(0,0,0,0.35);
            position: relative;
            z-index: 1;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------------- APPLY DEFAULT MODE ----------------
set_dark_mode()

# ---------------- HEADER ----------------
st.title("📰 Fake News Detector for Students")
st.caption(
    "AI-powered system to identify misinformation and help students "
    "verify news before trusting or sharing it."
)

st.markdown("---")

# ---------------- TABS ----------------
tab1, tab2 = st.tabs(["🔍 News Analysis", "ℹ️ About Project"])

# ================= TAB 1 =================
with tab1:
    st.subheader("Paste News Article")

    user_input = st.text_area(
        "Enter news content below:",
        height=200,
        placeholder="Paste the full news article here..."
    )

    analyze_btn = st.button("Analyze News 🧠")

    if analyze_btn:
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some news text to analyze.")
        else:
            cleaned = clean_text(user_input)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]
            confidence = model.predict_proba(vectorized).max()

            st.markdown("### 📊 Result")

            col1, col2 = st.columns(2)

            if prediction == 1:
                # ✅ REAL NEWS → CONFIRMED IMAGE
                set_image_background("assets/real_news_bg.webp")
                col1.success("✅ REAL NEWS CONFIRMED")
            else:
                # ❌ FAKE NEWS → WARNING IMAGE
                set_image_background("assets/fake_news_bg.jpg")
                col1.error("❌ FAKE NEWS DETECTED")

            col2.metric(
                label="Confidence Score",
                value=f"{confidence*100:.2f}%"
            )

            st.progress(int(confidence * 100))

# ================= TAB 2 =================
with tab2:
    st.subheader("About This Project")

    st.markdown(
        """
        **Fake News Detector for Students** is an AIML project that uses  
        **Natural Language Processing (NLP)** and **Machine Learning** to:

        - Analyze news articles  
        - Detect fake or misleading content  
        - Help students make informed decisions  

        **Technologies Used**
        - Python  
        - TF-IDF Vectorization  
        - Logistic Regression  
        - Streamlit  

        **Academic Use**
        - Mini / Major Project  
        - Hackathons  
        - Media literacy awareness  
        """
    )

st.markdown("---")
st.caption("Developed as an AIML Student Project 🎓")