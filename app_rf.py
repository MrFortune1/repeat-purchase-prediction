
# app_rf.py  (delivery_time forced >= 0, no city)
import gradio as gr
import pandas as pd
import joblib
from pathlib import Path

print("APP VERSION: repeat-purchase v3.1 (NO CITY, delivery_time >= 0)")

MODEL_PATH = Path("rf_pipeline.pkl")
if not MODEL_PATH.exists():
    raise FileNotFoundError("rf_pipeline.pkl not found in this folder.")
PIPE = joblib.load(MODEL_PATH)
print("Model loaded.")

NUMERIC = ["customer_tenure_days", "payment_value", "delivery_time_days", "shipping_delay_days"]
CATEG   = ["customer_state"]
FEATURES = NUMERIC + CATEG

BRA_STATES = [
    'AC','AL','AM','AP','BA','CE','DF','ES','GO','MA','MG','MS','MT',
    'PA','PB','PE','PI','PR','RJ','RN','RO','RR','RS','SC','SE','SP','TO'
]

def predict_sentence(tenure_days, payment_value, delivery_time_days, shipping_delay_days, customer_state):
    # --- server-side guardrails ---
    warn_lines = []
    if delivery_time_days is None:
        delivery_time_days = 0.0
    if delivery_time_days < 0:
        delivery_time_days = 0.0
        warn_lines.append("• Delivery time was negative; set to 0.")

    # shipping_delay_days can be negative (early), zero, or positive (late) -> keep as is
    row = pd.DataFrame([{
        "customer_tenure_days": tenure_days or 0,
        "payment_value":        payment_value or 0.0,
        "delivery_time_days":   delivery_time_days,
        "shipping_delay_days":  shipping_delay_days or 0.0,
        "customer_state":       customer_state or "SP",
    }], columns=FEATURES)

    for c in NUMERIC:
        row[c] = pd.to_numeric(row[c], errors="coerce").fillna(0.0)
    row["customer_state"] = row["customer_state"].astype(str).fillna("SP")

    prob = float(PIPE.predict_proba(row)[:, 1][0])  # probability of repeat purchase
    pct  = prob * 100.0

    if prob < 0.10:
        band, emoji = "Low", "🔴"
    elif prob < 0.30:
        band, emoji = "Medium", "🟠"
    else:
        band, emoji = "High", "🟢"

    sentence  = f"**The model predicts a {pct:.1f}% probability this customer will make a repeat purchase.**"
    band_line = f"{emoji} **Band:** {band}"
    details   = f"_Details:_ calibrated probability = {prob:.4f} (0–1)."
    warn_md   = ("<br/>".join(warn_lines)) if warn_lines else ""

    # Return an extra warn block as a small note below details
    if warn_md:
        details += f"<br/><span style='color:#d00'>Note:</span> {warn_md}"

    return sentence, band_line, details

with gr.Blocks(title="🛒 Repeat Purchase Probability") as demo:
    gr.Markdown("## 🛒 Customer Repeat Purchase Probability")
    gr.Markdown("Enter details below. Delivery time cannot be negative.")

    with gr.Row():
        tenure_in    = gr.Number(label="Customer tenure (days)", value=180, precision=0, minimum=0)
        payment_in   = gr.Number(label="Payment value (order)", value=150.0, minimum=0)
        # UI-level guard: minimum=0 blocks negative typing
        delivery_in  = gr.Number(label="Delivery time (days)", value=10.0, minimum=0)
        # shipping delay is allowed to be negative (early), so no minimum
        shipdelay_in = gr.Number(label="Shipping delay (days)  (negative = early, positive = late)", value=0.0)

    state_in = gr.Dropdown(choices=BRA_STATES, value="SP", label="Customer state")

    predict_btn = gr.Button("Predict probability", variant="primary")

    sentence_out = gr.Markdown()
    band_out     = gr.Markdown()
    details_out  = gr.Markdown()

    predict_btn.click(
        fn=predict_sentence,
        inputs=[tenure_in, payment_in, delivery_in, shipdelay_in, state_in],
        outputs=[sentence_out, band_out, details_out]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True, inbrowser=False)
