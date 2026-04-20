import pandas as pd
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)

# --- Load Model ---
import os
import pickle

model_path = os.path.join(os.path.dirname(__file__), "RidgeModel.pkl")
model = pickle.load(open(model_path, "rb"))
print("Model loaded successfully")

# --- Define available locations manually (you can expand this list) ---
locations = [
    '1st Phase JP Nagar', '2nd Stage Nagarbhavi', '5th Phase JP Nagar',
    'Banashankari', 'Whitefield', 'Yelahanka', 'Electronic City', 'Rajaji Nagar'
]

# --- Home Page Route ---
@app.route('/')
def home():
    return render_template('index.html', locations=sorted(locations), prediction=None)

# --- Prediction Route ---
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', locations=locations, prediction="Model not loaded properly!")

    try:
        # Get form values
        location = request.form.get('location')
        total_sqft = request.form.get('total_sqft')
        bhk = request.form.get('bhk')
        bath = request.form.get('bath')

        # Validation
        if not location or not total_sqft or not bhk or not bath:
            return render_template('index.html', locations=locations, prediction="⚠️ Please fill all fields!")

        total_sqft = float(total_sqft)
        bhk = int(bhk)
        bath = int(bath)

        print("Input received:", location, total_sqft, bhk, bath)  # Debug print

        # Create DataFrame (same columns as model expected)
        x = pd.DataFrame([[location, total_sqft, bath, bhk]],
                         columns=['location', 'total_sqft', 'bath', 'bhk'])

        # --- Prediction ---
        try:
            predicted_price = model.predict(x)[0]
            predicted_price = max(0,predicted_price)
            predicted_price = round(predicted_price, 2)
            print("✅ Predicted price:", predicted_price)
        except Exception as model_error:
            print("❌ Prediction Error:", model_error)
            predicted_price = "Model input mismatch. Retrain or adjust input columns."

        # Render result
        return render_template('index.html', locations=locations, prediction=predicted_price)

    except Exception as e:
        print("❌ Exception in predict():", e)
        return render_template('index.html', locations=locations, prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, port=8001)