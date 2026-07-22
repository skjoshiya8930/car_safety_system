import os
import joblib
import gradio as gr

# ==============================
# Load XGBoost Model
# ==============================

MODEL_FILE = "car_safety_model.pkl"

try:
    model = joblib.load(MODEL_FILE)
    print("✅ Model loaded successfully")

except Exception as e:
    print("❌ Model loading failed:", e)
    model = None


# ==============================
# Prediction Function
# ==============================

def predict_car_safety(
    buying_price,
    maintenance_cost,
    number_of_doors,
    number_of_persons,
    lug_boot,
    safety
):

    if model is None:
        return "❌ Model is not available. Check car_safety_model.pkl file."

    try:

        input_data = [[
            int(buying_price),
            int(maintenance_cost),
            int(number_of_doors),
            int(number_of_persons),
            int(lug_boot),
            int(safety)
        ]]

        prediction = model.predict(input_data)[0]


        result = {
            0: "Unacceptable (unacc)",
            1: "Acceptable (acc)",
            2: "Good (good)",
            3: "Very Good (vgood)"
        }


        decision = result.get(
            prediction,
            f"Unknown Class ({prediction})"
        )


        return f"""
🚙 Car Safety Evaluation Result

Final Decision: {decision}
"""


    except Exception as e:
        return f"❌ Prediction Error:\n{str(e)}"



# ==============================
# Gradio UI
# ==============================

description = """
# 🚙 Car Safety Evaluation System

This application predicts vehicle acceptability using an XGBoost Machine Learning Model.

Select car specifications and click Predict.

**Created by:** Sachin  
**Technology:** Python | XGBoost | Gradio | Render
"""


demo = gr.Interface(

    fn=predict_car_safety,

    inputs=[

        gr.Dropdown(
            choices=[
                ("Low",0),
                ("Medium",1),
                ("High",2),
                ("Very High",3)
            ],
            label="Buying Price"
        ),


        gr.Dropdown(
            choices=[
                ("Low",0),
                ("Medium",1),
                ("High",2),
                ("Very High",3)
            ],
            label="Maintenance Cost"
        ),


        gr.Dropdown(
            choices=[
                ("2 Doors",2),
                ("3 Doors",3),
                ("4 Doors",4),
                ("5+ Doors",5)
            ],
            label="Number of Doors"
        ),


        gr.Dropdown(
            choices=[
                ("2 Persons",2),
                ("4 Persons",4),
                ("More Persons",5)
            ],
            label="Number of Persons"
        ),


        gr.Dropdown(
            choices=[
                ("Small",0),
                ("Medium",1),
                ("Big",2)
            ],
            label="Luggage Boot Size"
        ),


        gr.Dropdown(
            choices=[
                ("Low Safety",0),
                ("Medium Safety",1),
                ("High Safety",2)
            ],
            label="Safety Rating"
        )

    ],


    outputs=gr.Textbox(
        label="Assessment Result",
        lines=5
    ),


    title="🚙 Car Safety Evaluation System",

    description=description

)



# ==============================
# Render Start
# ==============================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    print(f"Running on port {port}")

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
