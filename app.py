"""
Streamlit UI for Phishing Email Detection.

Run with:
    streamlit run app.py

Allows pasting an email (subject + body) and getting an instant
Phishing / Safe prediction with confidence and detected indicators.
"""

import streamlit as st

from src.predictor import PhishingPredictor

# ----------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="centered",
)

st.title("🛡️ Phishing Email Detector")
st.markdown(
    """
    Paste an email below to check whether it looks like a **phishing attempt**.
    The model uses TF-IDF text features plus URL/security heuristics
    (trained on the `Phishing_Email.csv` dataset).
    """
)

# ----------------------------------------------------------------------
# Load model (cached so it is only loaded once)
# ----------------------------------------------------------------------
@st.cache_resource
def get_predictor():
    return PhishingPredictor(model_dir="models")


try:
    predictor = get_predictor()
    model_ready = True
except FileNotFoundError as e:
    st.error(f"Model not found: {e}")
    st.info("Run `python -m src.train` first to train and save the model.")
    model_ready = False

# ----------------------------------------------------------------------
# Sample emails (for demonstration only - NOT used during training)
# ----------------------------------------------------------------------
SAMPLE_EMAILS = {
    "Phishing - Urgent account verification": {
        "subject": "URGENT: Your Account Credentials Require Immediate Verification",
        "body": (
            "Dear customer, We detected unusual activity on your banking account. "
            "Please click http://192.168.1.100/login-update/verify.php to re-verify "
            "your password immediately or your account will be suspended within 24 hours."
        ),
    },
    "Safe - Weekly team meeting": {
        "subject": "Weekly Team Sync & Sprint Planning - Tuesday 10 AM",
        "body": (
            "Hi team, Just a quick reminder about our weekly sync scheduled for "
            "tomorrow at 10 AM. We will review project milestones and sprint progress. "
            "See you there!"
        ),
    },
    "Phishing - Suspicious login detected": {
        "subject": "Security Notice: Suspicious Login Detected",
        "body": (
            "Your payment method requires update. Go to "
            "http://secure-banking-update-account.com/signin to confirm your billing "
            "details now."
        ),
    },
    "Phishing - Package delivery confirmation": {
        "subject": "Your package is waiting - confirm delivery",
        "body": (
            "Dear customer, Your package is being held at the distribution center. "
            "Please confirm your delivery preferences at "
            "http://track-package-delivery.com/confirm@phishing-evil.net to avoid "
            "return to sender. Act now!"
        ),
    },
    "Safe - Monthly newsletter": {
        "subject": "Tech Monthly Newsletter - August Edition",
        "body": (
            "Welcome to our monthly tech roundup! In this issue, we discuss machine "
            "learning deployment best practices and modern Web API designs. Read full "
            "articles on our official website https://example.com/blog."
        ),
    },
    "Safe - Personal email from a friend": {
        "subject": "Catching up - lunch next week?",
        "body": (
            "Hey! It's been a while. Would you be free for lunch next Tuesday? "
            "Let me know what time works for you. Looking forward to catching up!"
        ),
    },
}

# ----------------------------------------------------------------------
# Sample email loader (outside the form so it works reliably)
# ----------------------------------------------------------------------
with st.expander("📋 Load a sample email for testing"):
    sample_name = st.selectbox(
        "Choose a sample email:",
        list(SAMPLE_EMAILS.keys()),
        key="sample_selector",
    )
    if st.button("Load selected sample"):
        sample = SAMPLE_EMAILS[sample_name]
        st.session_state["subject"] = sample["subject"]
        st.session_state["body"] = sample["body"]
        st.success(f"Loaded sample: **{sample_name}**")

# ----------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------
default_subject = st.session_state.get("subject", "")
default_body = st.session_state.get("body", "")

with st.form("email_form"):
    subject = st.text_input(
        "Email Subject",
        value=default_subject,
        placeholder="e.g. URGENT: Verify your account",
    )
    body = st.text_area(
        "Email Body",
        value=default_body,
        height=250,
        placeholder="Paste the full email body here...",
    )
    submitted = st.form_submit_button("🔍 Analyze Email", type="primary")

# ----------------------------------------------------------------------
# Run prediction
# ----------------------------------------------------------------------
if submitted and model_ready:
    if not subject.strip() and not body.strip():
        st.warning("Please enter an email subject and/or body to analyze.")
    else:
        with st.spinner("Analyzing email..."):
            result = predictor.predict(subject, body)

        # --- Result display ---
        st.divider()
        st.subheader("📊 Analysis Result")

        pred = result["prediction"]
        confidence = result["confidence"]
        phishing_prob = result["phishing_probability"]

        if pred == "Phishing":
            st.error(f"🚨 **{pred}** — confidence {confidence:.2%}")
        else:
            st.success(f"✅ **{pred}** — confidence {confidence:.2%}")

        # Probability bars
        st.markdown("**Phishing probability:**")
        st.progress(float(phishing_prob))
        st.caption(f"{phishing_prob:.2%} phishing / {result['safe_probability']:.2%} safe")

        # Detected indicators
        st.subheader("🔎 Detected Indicators")
        indicators = result["indicators"]
        detected_list = indicators.get("detected_indicators", [])

        if detected_list:
            for item in detected_list:
                st.markdown(f"- {item}")
        else:
            st.markdown("_No obvious phishing indicators detected._")

        # Raw feature values (advanced)
        with st.expander("Show raw URL/security feature values"):
            feature_keys = [
                "url_count",
                "has_ip_url",
                "suspicious_url_keyword_count",
                "non_https_count",
                "max_url_length",
                "has_at_symbol",
                "suspicious_keyword_count",
            ]
            for key in feature_keys:
                st.write(f"**{key}:** {indicators.get(key, 'N/A')}")

elif submitted and not model_ready:
    st.error("Model is not available. Please train it first with `python -m src.train`.")

# ----------------------------------------------------------------------
# Footer / info
# ----------------------------------------------------------------------
st.divider()
st.caption(
    "Educational project — this tool is not a replacement for enterprise email security. "
    "Sample emails are for demonstration only and were not used during training."
)