import streamlit as st
import joblib

model = joblib.load("spam_model.joblib")

st.title("📩 SMS Spam Detector")
msg = st.text_area("Paste a message:")

if st.button("Check"):
    if msg.strip():
        prob = model.predict_proba([msg])[0][1]
        if prob >= 0.5:
            st.error(f"🚨 SPAM ({prob:.0%} confidence)")
        else:
            st.success(f"✅ Not spam ({1 - prob:.0%} confidence)")
    else:
        st.warning("Please enter a message.")