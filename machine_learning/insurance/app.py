import pickle
import gradio as gr
import pandas as pd

# Load the trained model
with open("insurance_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict_insurance(age, sex, bmi, children, smoker, region):
    row = {
        "age": int(age),
        "sex": 1 if sex.lower() == "female" else 0,
        "bmi": float(bmi),
        "children": int(children),
        "smoker": 1 if smoker.lower() == "yes" else 0,
        "region_northwest": 1 if region.lower() == "northwest" else 0,
        "region_southeast": 1 if region.lower() == "southeast" else 0,
        "region_southwest": 1 if region.lower() == "southwest" else 0,
    }

    df = pd.DataFrame([row])
    pred = model.predict(df)[0]

    annual_str = f"${pred:,.2f}"
    monthly_str = f"~${(pred / 12):,.2f} / month"

    # Health insights
    if bmi < 18.5:
        bmi_cat = "Underweight"
    elif bmi < 25:
        bmi_cat = "Normal (Healthy weight)"
    elif bmi < 30:
        bmi_cat = "Overweight"
    else:
        bmi_cat = "Obese (Higher Risk Factor)"

    smoker_impact = (
        "Smoking status significantly increases the premium by over $14,000+ per year."
        if smoker == "Yes"
        else "Non-smoker status keeps your rates at the standard baseline."
    )

    insight_md = f"""
### Analysis & Insights:
- **BMI Classification:** {bmi_cat} (BMI: {bmi})
- **Smoker Impact:** {smoker_impact}
- **Dependents:** {children} covered dependent(s)
- **Model Test Accuracy:** $R^2 = 0.8805$ (Random Forest Regressor)
"""
    return annual_str, monthly_str, insight_md


# Custom Gradio UI
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue")) as demo:
    gr.Markdown(
        """
        # Medical Insurance Cost Predictor
        Estimate expected annual health insurance charges using Machine Learning (Trained on the US Medical Cost Dataset).
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Patient Information")
            age = gr.Slider(
                minimum=18, maximum=100, value=30, step=1, label="Age (years)"
            )
            sex = gr.Radio(choices=["Male", "Female"], value="Female", label="Sex")
            bmi = gr.Slider(
                minimum=10.0,
                maximum=60.0,
                value=24.5,
                step=0.1,
                label="Body Mass Index (BMI)",
            )
            children = gr.Slider(
                minimum=0, maximum=10, value=1, step=1, label="Children / Dependents"
            )
            smoker = gr.Radio(
                choices=["No", "Yes"], value="No", label="Do you smoke?"
            )
            region = gr.Dropdown(
                choices=["Northwest", "Northeast", "Southeast", "Southwest"],
                value="Northwest",
                label="US Region",
            )
            predict_btn = gr.Button("Calculate Estimate", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("### Prediction Results")
            out_annual = gr.Textbox(
                label="Estimated Annual Charges",
                interactive=False,
                placeholder="$0.00",
            )
            out_monthly = gr.Textbox(
                label="Estimated Monthly Payment",
                interactive=False,
                placeholder="$0.00 / month",
            )
            out_insights = gr.Markdown()

    # Pre-set examples for visitors to click
    gr.Examples(
        examples=[
            [19, "Female", 27.9, 0, "Yes", "Southwest"],
            [30, "Female", 24.5, 1, "No", "Northwest"],
            [54, "Male", 33.7, 2, "Yes", "Southeast"],
            [61, "Female", 29.1, 0, "No", "Northwest"],
        ],
        inputs=[age, sex, bmi, children, smoker, region],
        outputs=[out_annual, out_monthly, out_insights],
        fn=predict_insurance,
        cache_examples=False,
    )

    predict_btn.click(
        fn=predict_insurance,
        inputs=[age, sex, bmi, children, smoker, region],
        outputs=[out_annual, out_monthly, out_insights],
    )

if __name__ == "__main__":
    demo.launch()

