import streamlit as st
import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# =============================
# Page config
# =============================
st.set_page_config(
    page_title="Customer Support Automation System",
    layout="wide"
)

# =============================
# Load Classifier (DistilBERT)
# =============================
@st.cache_resource
def load_classifier():
    tokenizer = DistilBertTokenizerFast.from_pretrained(
        "models/distilbert_ticket_classifier"
    )
    model = DistilBertForSequenceClassification.from_pretrained(
        "models/distilbert_ticket_classifier"
    )
    model.eval()
    return tokenizer, model

clf_tokenizer, clf_model = load_classifier()

# =============================
# Load SLM (FLAN-T5 — PyTorch)
# =============================
@st.cache_resource
def load_slm():
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    model.eval()
    return tokenizer, model

slm_tokenizer, slm_model = load_slm()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
clf_model.to(DEVICE)
slm_model.to(DEVICE)

# =============================
# Label mapping (LOCKED)
# =============================
id2label = {
    0: "account",
    1: "billing",
    2: "other",
    3: "technical"
}

TEAM_MAP = {
    "billing": "Finance / Billing Team",
    "technical": "Technical Support (Tier 1 / Tier 2)",
    "account": "Account Operations Team",
    "other": "General Support Team"
}

# =============================
# Helper functions
# =============================
def classify_ticket(text):
    inputs = clf_tokenizer(
        text,
        truncation=True,
        padding=True,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = clf_model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]

    idx = torch.argmax(probs).item()
    return id2label[idx], float(probs[idx])


def infer_urgency(text, confidence):
    keywords = ["urgent", "asap", "immediately", "not working", "locked"]
    if any(k in text.lower() for k in keywords) or confidence > 0.9:
        return "High"
    elif confidence > 0.75:
        return "Medium"
    return "Low"


def generate_reply(name, label, urgency):
    prompt = (
        f"Write ONE professional customer support sentence.\n"
        f"Customer: {name}\n"
        f"Issue: {label}\n"
        f"Urgency: {urgency}\n"
        f"Sentence:"
    )

    inputs = slm_tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = slm_model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            repetition_penalty=2.0,
            no_repeat_ngram_size=3
        )

    text = slm_tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    if len(text.split()) < 6:
        text = (
            f"Hi {name}, we understand your {label} issue is "
            f"{urgency.lower()}, and our team is actively working on it."
        )

    return text

# =============================
# Session state
# =============================
if "ticket" not in st.session_state:
    st.session_state.ticket = None

# =============================
# Sidebar Navigation
# =============================
page = st.sidebar.radio(
    "Navigation",
    ["Submit Ticket", "Support Agent Dashboard", "System Overview"]
)

# =====================================================
# PAGE 1 — Submit Ticket
# =====================================================
if page == "Submit Ticket":

    st.title("🎫 Customer Support Automation System")
    st.subheader("Submit a Support Ticket")

    name = st.text_input("Your Name")
    subject = st.text_input("Ticket Subject")
    description = st.text_area("Ticket Description", height=150)

    if st.button("Analyze Ticket"):
        if not subject or not description:
            st.warning("Please fill in ticket subject and description.")
        else:
            full_text = f"{subject} {description}".strip()

            label, confidence = classify_ticket(full_text)
            urgency = infer_urgency(full_text, confidence)
            reply = generate_reply(name, label, urgency)
            team = TEAM_MAP[label]

            st.session_state.ticket = {
                "name": name,
                "subject": subject,
                "description": description,
                "label": label,
                "confidence": round(confidence, 3),
                "urgency": urgency,
                "reply": reply,
                "team": team
            }

            # ✅ 1. SUCCESS MESSAGE
            st.success("Ticket analyzed successfully")

            # ✅ 2. AUTO-GENERATED REPLY
            st.markdown("### ✉️ Auto-Generated Reply")
            st.info(reply)

            # ✅ 3. ANALYSIS RESULTS (slightly smaller)
            st.markdown("#### 🔍 Analysis Results")
            st.markdown(f"**Predicted Category:** {label}")
            st.markdown(f"**Confidence Score:** {round(confidence, 3)}")
            st.markdown(f"**Urgency Level:** {urgency}")
            st.markdown(f"**Assigned Team:** {team}")

# =====================================================
# PAGE 2 — Support Agent Dashboard
# =====================================================
elif page == "Support Agent Dashboard":

    st.title("🧑‍💼 Support Agent Dashboard")

    ticket = st.session_state.ticket

    if not ticket:
        st.warning("No ticket submitted yet.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Customer Details")
            st.write("**Name:**", ticket["name"])
            st.write("**Subject:**", ticket["subject"])
            st.write("**Issue Category:**", ticket["label"])
            st.write("**Confidence:**", ticket["confidence"])
            st.write("**Urgency:**", ticket["urgency"])

        with col2:
            st.subheader("Routing & Response")
            st.write("**Assigned Team:**", ticket["team"])
            st.text_area(
                "Auto-Generated Reply",
                value=ticket["reply"],
                height=120
            )

# =====================================================
# PAGE 3 — System Overview
# =====================================================
else:

    st.title("⚙️ System Overview")

    st.markdown("""
**Classifier:** DistilBERT (fine-tuned)  
**SLM:** FLAN-T5-Small (PyTorch, local)  

### Performance
- Macro-F1 (Holdout): **0.9975**

### Runtime
- Device: **GPU**
- GPU: **NVIDIA GeForce RTX 2050**

### Design Principle
The system separates deterministic classification from controlled
language generation to ensure reliable, safe, and production-ready AI.
""")
