# repeat-purchase-prediction
Predict the probability a customer will make a repeat purchase. Gradio app + trained model
# 🛒 Repeat Purchase Prediction (Gradio)

Predict the probability that a customer will make a **repeat purchase**.  
Includes a simple Gradio UI for non-technical users.

## Run locally
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app_rf.py


http://127.0.0.1:7860
