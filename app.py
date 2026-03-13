from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the model and columns
model = pickle.load(open('thyroid_model.pkl', 'rb'))
model_columns = pickle.load(open('model_columns.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        input_features = [float(x) for x in request.form.values()]
        
        # Convert to DataFrame with correct column names
        final_features = pd.DataFrame([input_features], columns=model_columns)
        
        # Make prediction
        prediction = model.predict(final_features)
        
        output = "THYROID POSITIVE (Abnormal)" if prediction[0] == 1 else "THYROID NEGATIVE (Normal)"
        color = "danger" if prediction[0] == 1 else "success"
        
        return render_template('index.html', prediction_text=output, alert_class=color)
    
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}", alert_class="warning")

if __name__ == "__main__":
    app.run(debug=True)