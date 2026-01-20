"""
Flask API for Customer Segmentation Predictions
Provides web endpoints for real-time customer segment predictions
"""

from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

app = Flask(__name__)

# Global variables for model artifacts
model = None
scaler = None
metadata = None
feature_cols = None

def load_models():
    """Load model artifacts on startup"""
    global model, scaler, metadata, feature_cols
    
    try:
        # Load trained model
        model = joblib.load('models/segmentation_model.pkl')
        print("✅ Model loaded successfully")
        
        # Load scaler
        scaler = joblib.load('models/scaler.pkl')
        print("✅ Scaler loaded successfully")
        
        # Load metadata
        with open('models/metadata.json', 'r') as f:
            metadata = json.load(f)
        print("✅ Metadata loaded successfully")
        
        # Extract feature names
        feature_cols = metadata['feature_names']
        
        print(f"\n🚀 API Ready!")
        print(f"   Model: {metadata['model_type']}")
        print(f"   Clusters: {metadata['n_clusters']}")
        print(f"   Training Date: {metadata['training_date']}")
        print(f"   Features: {metadata['num_features']}")
        
        return True
    except Exception as e:
        print(f"❌ Error loading models: {str(e)}")
        return False

def prepare_features(customer_data):
    """
    Prepare and engineer features from customer data
    
    Args:
        customer_data: Dict with spending information
    
    Returns:
        DataFrame with all required features
    """
    # Extract spending features
    features = {
        'grocery_spending': customer_data.get('grocery_spending', 0),
        'entertainment_spending': customer_data.get('entertainment_spending', 0),
        'travel_spending': customer_data.get('travel_spending', 0),
        'education_spending': customer_data.get('education_spending', 0),
        'health_spending': customer_data.get('health_spending', 0),
        'pet_spending': customer_data.get('pet_spending', 0)
    }
    
    # Calculate derived features
    features['total_spending'] = sum([
        features['grocery_spending'],
        features['entertainment_spending'],
        features['travel_spending'],
        features['education_spending'],
        features['health_spending'],
        features['pet_spending']
    ])
    
    # Transaction frequency (use provided or default)
    features['transaction_frequency'] = customer_data.get('transaction_frequency', 25)
    
    # Average transaction amount
    if features['transaction_frequency'] > 0:
        features['avg_transaction_amount'] = (
            features['total_spending'] / features['transaction_frequency']
        )
    else:
        features['avg_transaction_amount'] = 0
    
    # Create DataFrame with correct column order
    X = pd.DataFrame([features])[feature_cols]
    
    return X

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'service': 'Customer Segmentation API',
        'version': '1.0.0',
        'model_type': metadata['model_type'] if metadata else 'Not loaded',
        'n_clusters': metadata['n_clusters'] if metadata else 'N/A',
        'endpoints': {
            'health': '/',
            'predict': '/predict (POST)',
            'batch_predict': '/batch_predict (POST)',
            'clusters': '/clusters (GET)',
            'model_info': '/model_info (GET)'
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict customer segment for a single customer
    
    Expected JSON format:
    {
        "customer_id": "CUST-12345",
        "grocery_spending": 450,
        "entertainment_spending": 200,
        "travel_spending": 300,
        "education_spending": 100,
        "health_spending": 500,
        "pet_spending": 150,
        "transaction_frequency": 28  # optional
    }
    """
    try:
        # Check if models are loaded
        if model is None or scaler is None:
            return jsonify({
                'error': 'Models not loaded. Please restart the server.'
            }), 500
        
        # Get customer data from request
        customer_data = request.get_json()
        
        if not customer_data:
            return jsonify({
                'error': 'No data provided. Please send JSON data.'
            }), 400
        
        # Validate required fields
        required_fields = [
            'grocery_spending', 'entertainment_spending', 'travel_spending',
            'education_spending', 'health_spending', 'pet_spending'
        ]
        
        missing_fields = [field for field in required_fields if field not in customer_data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        # Prepare features
        X = prepare_features(customer_data)
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Predict cluster
        cluster_id = int(model.predict(X_scaled)[0])
        
        # Get distances to all cluster centers
        distances = model.transform(X_scaled)[0]
        assigned_distance = float(distances[cluster_id])
        
        # Get cluster information
        cluster_info = metadata['cluster_descriptions'][str(cluster_id)]
        insurance_rec = metadata['insurance_recommendations'][str(cluster_id)]
        
        # Prepare response
        response = {
            'customer_id': customer_data.get('customer_id', 'N/A'),
            'prediction': {
                'cluster_id': cluster_id,
                'segment_name': cluster_info['description'],
                'dominant_category': cluster_info['dominant_category'],
                'confidence': {
                    'distance_to_center': round(assigned_distance, 4),
                    'quality': 'high' if assigned_distance < 5 else 'medium' if assigned_distance < 10 else 'low'
                }
            },
            'customer_profile': {
                'total_monthly_spending': round(X['total_spending'].values[0], 2),
                'avg_transaction_amount': round(X['avg_transaction_amount'].values[0], 2),
                'transaction_frequency': int(X['transaction_frequency'].values[0])
            },
            'recommendation': {
                'insurance_product': insurance_rec,
                'priority': 'high' if X['total_spending'].values[0] > 1500 else 'medium'
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict segments for multiple customers
    
    Expected JSON format:
    {
        "customers": [
            {
                "customer_id": "CUST-001",
                "grocery_spending": 450,
                ...
            },
            {
                "customer_id": "CUST-002",
                "grocery_spending": 300,
                ...
            }
        ]
    }
    """
    try:
        # Check if models are loaded
        if model is None or scaler is None:
            return jsonify({
                'error': 'Models not loaded. Please restart the server.'
            }), 500
        
        # Get batch data
        data = request.get_json()
        
        if not data or 'customers' not in data:
            return jsonify({
                'error': 'Invalid format. Expected {"customers": [...]}'
            }), 400
        
        customers = data['customers']
        
        if not isinstance(customers, list) or len(customers) == 0:
            return jsonify({
                'error': 'customers must be a non-empty list'
            }), 400
        
        # Process each customer
        predictions = []
        errors = []
        
        for idx, customer_data in enumerate(customers):
            try:
                # Prepare features
                X = prepare_features(customer_data)
                
                # Scale and predict
                X_scaled = scaler.transform(X)
                cluster_id = int(model.predict(X_scaled)[0])
                distances = model.transform(X_scaled)[0]
                assigned_distance = float(distances[cluster_id])
                
                # Get cluster info
                cluster_info = metadata['cluster_descriptions'][str(cluster_id)]
                insurance_rec = metadata['insurance_recommendations'][str(cluster_id)]
                
                predictions.append({
                    'customer_id': customer_data.get('customer_id', f'Customer-{idx}'),
                    'cluster_id': cluster_id,
                    'segment_name': cluster_info['description'],
                    'insurance_recommendation': insurance_rec,
                    'total_spending': round(X['total_spending'].values[0], 2),
                    'distance_to_center': round(assigned_distance, 4)
                })
                
            except Exception as e:
                errors.append({
                    'customer_index': idx,
                    'customer_id': customer_data.get('customer_id', f'Customer-{idx}'),
                    'error': str(e)
                })
        
        response = {
            'total_customers': len(customers),
            'successful_predictions': len(predictions),
            'failed_predictions': len(errors),
            'predictions': predictions,
            'timestamp': datetime.now().isoformat()
        }
        
        if errors:
            response['errors'] = errors
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Batch prediction failed: {str(e)}'
        }), 500

@app.route('/clusters', methods=['GET'])
def get_clusters():
    """Get information about all clusters"""
    try:
        if metadata is None:
            return jsonify({
                'error': 'Metadata not loaded'
            }), 500
        
        clusters = []
        for cluster_id in range(metadata['n_clusters']):
            cluster_info = metadata['cluster_descriptions'][str(cluster_id)]
            insurance_rec = metadata['insurance_recommendations'][str(cluster_id)]
            
            clusters.append({
                'cluster_id': cluster_id,
                'segment_name': cluster_info['description'],
                'dominant_category': cluster_info['dominant_category'],
                'avg_total_spending': round(cluster_info['avg_total_spending'], 2),
                'customer_count': cluster_info['size'],
                'percentage': round(cluster_info['percentage'], 2),
                'insurance_recommendation': insurance_rec
            })
        
        return jsonify({
            'total_clusters': metadata['n_clusters'],
            'clusters': clusters
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Failed to get clusters: {str(e)}'
        }), 500

@app.route('/model_info', methods=['GET'])
def get_model_info():
    """Get detailed model information"""
    try:
        if metadata is None:
            return jsonify({
                'error': 'Metadata not loaded'
            }), 500
        
        return jsonify({
            'model': {
                'type': metadata['model_type'],
                'training_date': metadata['training_date'],
                'training_time_seconds': metadata['training_time_seconds'],
                'n_clusters': metadata['n_clusters'],
                'n_features': metadata['num_features']
            },
            'features': metadata['feature_names'],
            'performance_metrics': metadata['metrics'],
            'data_info': metadata['data_info']
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Failed to get model info: {str(e)}'
        }), 500

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': {
            'health': '/',
            'predict': '/predict (POST)',
            'batch_predict': '/batch_predict (POST)',
            'clusters': '/clusters (GET)',
            'model_info': '/model_info (GET)'
        }
    }), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors"""
    return jsonify({
        'error': 'Internal server error',
        'message': str(e)
    }), 500

if __name__ == '__main__':
    print("=" * 80)
    print("🚀 CUSTOMER SEGMENTATION API")
    print("=" * 80)
    
    # Load models on startup
    if load_models():
        print("\n" + "=" * 80)
        print("📡 Starting Flask Server...")
        print("=" * 80)
        print("\n💡 API Endpoints:")
        print("   • Health Check:     GET  http://localhost:5000/")
        print("   • Single Predict:   POST http://localhost:5000/predict")
        print("   • Batch Predict:    POST http://localhost:5000/batch_predict")
        print("   • Get Clusters:     GET  http://localhost:5000/clusters")
        print("   • Model Info:       GET  http://localhost:5000/model_info")
        print("\n" + "=" * 80)
        
        # Run the app
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\n❌ Failed to load models. Please check that model files exist.")
        print("   Expected files:")
        print("   • models/segmentation_model.pkl")
        print("   • models/scaler.pkl")
        print("   • models/metadata.json")
