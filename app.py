from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app) 

data = pd.read_csv('6g_traffic_data.csv')
traffic_data = data[['Bandwidth_Tbps']].values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(traffic_data)
model = load_model('6g_traffic_lstm.keras') 

@app.route('/api/forecast', methods=['GET'])
def get_forecast():
    last_60_steps = scaled_data[-60:]
    X_input = np.reshape(last_60_steps, (1, 60, 1))
    prediction_scaled = model.predict(X_input)
    prediction_actual = scaler.inverse_transform(prediction_scaled)
    history_actual = traffic_data[-8:].flatten().tolist()
    
    return jsonify({
        'history': history_actual,
        'next_prediction': float(prediction_actual[0][0])
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000) 