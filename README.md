# 🎫 Customer Support Automation System

An end-to-end AI-powered system that automatically classifies customer support tickets, detects urgency, routes them to the correct team, and generates professional responses using a hybrid ML + SLM architecture.

---

##  Features

- Automatic ticket classification (Account / Billing / Technical / Other)
- Urgency detection
- Team routing
- AI-generated customer replies
- Support agent dashboard
- GPU-accelerated inference
- Production-style architecture

---

##  Architecture

- **Classifier:** Fine-tuned DistilBERT (PyTorch)
- **Language Generation:** FLAN-T5 Small (SLM)
- **Frontend:** Streamlit
- **Deployment:** Local / Cloud-ready

The system intentionally separates:
- Deterministic prediction (classification & routing)
- Controlled language generation (response drafting)

This ensures reliability, explainability, and safety.

---

##  Model Performance

- **Macro-F1 (Holdout): 0.9975**
- High precision & recall across all classes

---

##  Application Pages

### 1️ Ticket Submission
- Customer submits ticket
- System analyzes and responds instantly

### 2️ Support Agent Dashboard
- View ticket details
- See confidence, urgency, routing
- Review or edit auto-generated reply

### 3️ System Overview
- Model details
- Performance metrics
- Runtime device information

---
##  Application Screenshots

### Ticket Submission (Initial State)
![Ticket Submission Empty](screenshots/ticket_submission_empty.png)

### Ticket Analysis Result
![Ticket Submission Result](screenshots/ticket_submission_result.png)
