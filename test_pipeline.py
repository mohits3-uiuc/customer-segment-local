"""
Customer Segmentation Prediction Pipeline

Loads trained model and makes predictions on new customer data.
Provides segment assignments and insurance recommendations.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime


class CustomerSegmentationPredictor:
    """Production inference pipeline for customer segmentation"""
    
    def __init__(self):
        """Initialize predictor"""
        self.model = None
        self.scaler = None
        self.metadata = None
        self.feature_names = None
        
    def load_model(self):
        """Load trained model and artifacts"""
        print("=" * 70)
        print("LOADING SEGMENTATION MODEL".center(70))
        print("=" * 70)
        
        # Load model
        model_path = 'models/segmentation_model.pkl'
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ Model not found at {model_path}. Please train the model first.")
        
        self.model = joblib.load(model_path)
        print(f"\n✅ Model loaded from: {model_path}")
        
        # Load scaler
        scaler_path = 'models/scaler.pkl'
        self.scaler = joblib.load(scaler_path)
        print(f"✅ Scaler loaded from: {scaler_path}")
        
        # Load metadata
        metadata_path = 'models/metadata.json'
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        print(f"✅ Metadata loaded from: {metadata_path}")
        
        self.feature_names = self.metadata['feature_names']
        
        print(f"\n📊 Model Information:")
        print(f"   • Model type: {self.metadata['model_type']}")
        print(f"   • Training date: {self.metadata['training_date']}")
        print(f"   • Number of clusters: {self.metadata['n_clusters']}")
        print(f"   • Number of features: {self.metadata['num_features']}")
        print(f"   • Silhouette score: {self.metadata['metrics']['silhouette_score']:.4f}")
        
        print("\n" + "=" * 70)
        
        return True
    
    def prepare_features(self, customer_data):
        """Prepare features for prediction"""
        df = customer_data.copy()
        
        # Calculate derived features if needed
        spending_cols = ['grocery_spending', 'entertainment_spending', 'travel_spending',
                        'education_spending', 'health_spending', 'pet_spending']
        
        # Total spending
        if 'total_spending' not in df.columns:
            df['total_spending'] = df[spending_cols].sum(axis=1)
        
        # Average transaction amount
        if 'avg_transaction_amount' not in df.columns:
            if 'transaction_frequency' in df.columns:
                df['avg_transaction_amount'] = df['total_spending'] / df['transaction_frequency']
            else:
                df['transaction_frequency'] = 20  # Default
                df['avg_transaction_amount'] = df['total_spending'] / 20
        
        # Ensure transaction frequency exists
        if 'transaction_frequency' not in df.columns:
            df['transaction_frequency'] = 20
        
        # Select features in correct order
        X = df[self.feature_names].copy()
        
        return X
    
    def predict_segment(self, customer_data):
        """
        Predict customer segment
        
        Args:
            customer_data: DataFrame with customer spending information
            
        Returns:
            DataFrame with predictions and recommendations
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        print("\n" + "=" * 70)
        print("MAKING PREDICTIONS".center(70))
        print("=" * 70)
        
        # Prepare features
        X = self.prepare_features(customer_data)
        
        print(f"\n📊 Processing {len(X)} customers...")
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Predict clusters
        predictions = self.model.predict(X_scaled)
        
        # Calculate distances to cluster centers (for confidence)
        distances = self.model.transform(X_scaled)
        min_distances = distances.min(axis=1)
        
        # Create results dataframe
        results = customer_data.copy()
        results['segment'] = predictions
        results['confidence'] = 1 / (1 + min_distances)  # Higher confidence = closer to center
        
        # Add insurance recommendations
        insurance_recs = self.metadata.get('insurance_recommendations', {})
        results['insurance_recommendation'] = results['segment'].map(insurance_recs)
        
        # Add segment description
        results['segment_description'] = results.apply(
            lambda row: self._get_segment_description(row, X.loc[row.name]),
            axis=1
        )
        
        print(f"✅ Predictions generated successfully!")
        print("\n" + "=" * 70)
        
        return results
    
    def _get_segment_description(self, row, spending_features):
        """Generate human-readable segment description"""
        spending_cols = ['grocery_spending', 'entertainment_spending', 'travel_spending',
                        'education_spending', 'health_spending', 'pet_spending']
        
        # Get spending amounts
        spending = {col.replace('_spending', ''): spending_features[col] 
                   for col in spending_cols if col in spending_features.index}
        
        # Find top 2 spending categories
        sorted_spending = sorted(spending.items(), key=lambda x: x[1], reverse=True)
        top_categories = [cat.title() for cat, _ in sorted_spending[:2]]
        
        description = f"High {' & '.join(top_categories)} Spender"
        
        return description
    
    def predict_single(self, customer_dict):
        """
        Predict segment for a single customer
        
        Args:
            customer_dict: Dictionary with customer information
            
        Returns:
            Dictionary with prediction results
        """
        df = pd.DataFrame([customer_dict])
        results = self.predict_segment(df)
        
        return results.iloc[0].to_dict()
    
    def predict_batch(self, csv_path):
        """
        Predict segments for customers from CSV file
        
        Args:
            csv_path: Path to CSV file with customer data
            
        Returns:
            DataFrame with predictions
        """
        print(f"\n📂 Loading data from: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"   ✅ Loaded {len(df)} customers")
        
        results = self.predict_segment(df)
        
        return results
    
    def display_results(self, results, top_n=None):
        """Display prediction results in a formatted way"""
        print("\n" + "=" * 70)
        print("PREDICTION RESULTS".center(70))
        print("=" * 70)
        
        if top_n:
            results = results.head(top_n)
        
        for idx, row in results.iterrows():
            print(f"\n{'─' * 70}")
            print(f"Customer: {row.get('customer_id', f'Customer {idx+1}')}")
            print(f"{'─' * 70}")
            print(f"   📊 Segment: {row['segment']}")
            print(f"   📝 Description: {row['segment_description']}")
            print(f"   💯 Confidence: {row['confidence']*100:.1f}%")
            print(f"   🏥 Recommendation: {row['insurance_recommendation']}")
            
            # Show top spending categories
            spending_cols = ['grocery_spending', 'entertainment_spending', 'travel_spending',
                           'education_spending', 'health_spending', 'pet_spending']
            spending_data = {col: row.get(col, 0) for col in spending_cols if col in row.index}
            
            if spending_data:
                sorted_spending = sorted(spending_data.items(), key=lambda x: x[1], reverse=True)
                print(f"\n   💰 Top Spending Categories:")
                for col, amount in sorted_spending[:3]:
                    category = col.replace('_spending', '').title()
                    print(f"      • {category:15s}: ${amount:8.2f}")
            
            if 'total_spending' in row.index:
                print(f"\n   💵 Total Spending: ${row['total_spending']:.2f}")
        
        print("\n" + "=" * 70)
    
    def save_predictions(self, results, output_path):
        """Save predictions to CSV file"""
        results.to_csv(output_path, index=False)
        print(f"\n💾 Predictions saved to: {output_path}")
        print(f"   📊 {len(results)} predictions written")


def main():
    """Main execution for testing predictions"""
    print("\n" + "=" * 70)
    print("CUSTOMER SEGMENTATION - PREDICTION PIPELINE".center(70))
    print("=" * 70)
    
    # Initialize predictor
    predictor = CustomerSegmentationPredictor()
    
    # Load model
    predictor.load_model()
    
    # Test with API test samples if available
    test_file = 'data/api_test_samples.csv'
    
    if os.path.exists(test_file):
        print(f"\n🧪 Testing with: {test_file}")
        results = predictor.predict_batch(test_file)
        
        # Display results
        predictor.display_results(results, top_n=5)
        
        # Save predictions
        output_file = 'data/predictions_output.csv'
        predictor.save_predictions(results, output_file)
        
        # Summary statistics
        print("\n" + "=" * 70)
        print("PREDICTION SUMMARY".center(70))
        print("=" * 70)
        
        print(f"\n📊 Segment Distribution:")
        segment_counts = results['segment'].value_counts().sort_index()
        for segment, count in segment_counts.items():
            percentage = (count / len(results)) * 100
            insurance = predictor.metadata['insurance_recommendations'].get(str(segment), 'N/A')
            print(f"   Segment {segment}: {count:2d} customers ({percentage:5.1f}%) - {insurance}")
        
        print(f"\n💰 Spending Statistics:")
        if 'total_spending' in results.columns:
            print(f"   Average: ${results['total_spending'].mean():.2f}")
            print(f"   Median:  ${results['total_spending'].median():.2f}")
            print(f"   Min:     ${results['total_spending'].min():.2f}")
            print(f"   Max:     ${results['total_spending'].max():.2f}")
        
        print("\n" + "=" * 70)
        print("✅ PREDICTION PIPELINE COMPLETE!".center(70))
        print("=" * 70)
        
    else:
        print(f"\n⚠️ Test file not found: {test_file}")
        print(f"   Run 'python generate_sample_data.py' first to create test data")
        
        # Demo single prediction
        print("\n📝 Demo: Single Customer Prediction")
        demo_customer = {
            'customer_id': 'DEMO-001',
            'age': 35,
            'income_level': 'Medium',
            'state': 'CA',
            'grocery_spending': 400,
            'entertainment_spending': 200,
            'travel_spending': 150,
            'education_spending': 100,
            'health_spending': 500,
            'pet_spending': 50
        }
        
        result = predictor.predict_single(demo_customer)
        
        print(f"\n   Customer: {result['customer_id']}")
        print(f"   Segment: {result['segment']}")
        print(f"   Description: {result['segment_description']}")
        print(f"   Recommendation: {result['insurance_recommendation']}")


if __name__ == "__main__":
    main()
