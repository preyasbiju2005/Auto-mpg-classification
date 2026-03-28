from flask import Flask, render_template, request
import pandas as pd
import logging
from model_trainer import ModelTrainer

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize and train models on startup
logging.info("🔄 Initializing Model Trainer...")
trainer = ModelTrainer(csv_path="auto-mpg.data.csv")
trainer.train_models() 
logging.info("✅ Models trained and plots generated.")

dt_model = trainer.dt_model
nb_model = trainer.nb_model

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_dt = None
    prediction_nb = None
    confidence_dt = None
    nb_probabilities = None
    similar_vehicles = None 
    error_message = None

    # Image paths
    tree_image = "/static/tree_visual.png"
    scatter_image = "/static/scatter_plot.png"
    contrib_image = "/static/feature_contrib.png"
    comparison_image = "/static/comparison_graph.png"
    similarity_image = "/static/similarity_comparison.png" # NEW IMAGE PATH

    input_data_dict = {
        "cylinders": "", "displacement": "", "horsepower": "",
        "weight": "", "acceleration": "", "model_year": "", "origin": ""
    }


    if request.method == "POST":
        try:
            input_data_dict = {
                "cylinders": float(request.form["cylinders"]),
                "displacement": float(request.form["displacement"]),
                "horsepower": float(request.form["horsepower"]),
                "weight": float(request.form["weight"]),
                "acceleration": float(request.form["acceleration"]),
                "model_year": float(request.form["model_year"]),
                "origin": float(request.form["origin"])
            }
            
            input_df = pd.DataFrame([input_data_dict])
            
            # --- Generate Plot and Predictions ---
            trainer.plot_comparison_graph(input_df)
            prediction_dt = dt_model.predict(input_df)[0]
            prob_array_dt = dt_model.predict_proba(input_df)[0]
            classes = dt_model.classes_
            predicted_class_index = list(classes).index(prediction_dt)
            confidence_dt = prob_array_dt[predicted_class_index] * 100 
            prediction_nb = nb_model.predict(input_df)[0]
            prob_array_nb = nb_model.predict_proba(input_df)[0]
            nb_probabilities = [
                {"class": classes[i], "prob": prob_array_nb[i] * 100}
                for i in range(len(classes))
            ]
            
            # --- Find ALL Similar Vehicles ---
            similar_vehicles = trainer.find_similar_vehicles(input_df)
            
            # --- Generate Similarity Bar Chart ---
            if similar_vehicles:
                trainer.plot_similarity_comparison(input_df, similar_vehicles)

            logging.info(f"✅ DT Prediction: {prediction_dt}")

        except Exception as e:
            error_message = f"Prediction error: {str(e)}"
            logging.error(error_message)

    return render_template(
        "index.html",
        input_data=input_data_dict,
        prediction_dt=prediction_dt,
        prediction_nb=prediction_nb,
        confidence_dt=confidence_dt,
        nb_probabilities=nb_probabilities,
        similar_vehicles=similar_vehicles,
        error_msg=error_message,
        tree_image=tree_image,
        scatter_image=scatter_image,
        contrib_image=contrib_image,
        comparison_image=comparison_image,
        similarity_image=similarity_image
    )


if __name__ == "__main__":
    app.run(debug=True)