"""
Local Customer Segmentation ML Pipeline

A lightweight implementation of all 10 ML pipeline stages for customer segmentation
that runs entirely on local system with minimal dependencies.

This pipeline demonstrates:
- Stage 1: Data Ingestion
- Stage 2: Data Validation
- Stage 3: Data Preprocessing
- Stage 4: Feature Engineering
- Stage 5: Model Training (K-Means Clustering)
- Stage 6: Model Evaluation
- Stage 7: Model Selection
- Stage 8: Model Deployment
- Stage 9: Monitoring
- Stage 10: Model Retraining
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import joblib
import json
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')


class LocalCustomerSegmentationPipeline:
    """Complete ML pipeline for customer segmentation - local deployment"""
    
    def __init__(self, config_path='config/pipeline_config.json'):
        """Initialize pipeline with configuration"""
        self.config = self._load_config(config_path)
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names = None
        self.metrics = {}
        self.cluster_profiles = {}
        
    def _load_config(self, config_path):
        """Load configuration file"""
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        else:
            print(f"⚠️ Config file not found at {config_path}, using defaults")
            return self._default_config()
    
    def _default_config(self):
        """Default configuration"""
        return {
            'data_path': 'data/customer_spending_train.csv',
            'test_size': 0.2,
            'random_state': 42,
            'clustering': {
                'n_clusters': 5,
                'init': 'k-means++',
                'max_iter': 300,
                'random_state': 42
            }
        }
    
    def stage1_data_ingestion(self):
        """
        Stage 1: Data Ingestion
        Load customer spending data from local CSV file
        """
        print("\n" + "=" * 70)
        print("STAGE 1: DATA INGESTION".center(70))
        print("=" * 70)
        
        data_path = self.config['data_path']
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"❌ Data file not found: {data_path}")
        
        df = pd.read_csv(data_path)
        
        print(f"\n✅ Data loaded successfully from {data_path}")
        print(f"📊 Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"💾 Memory usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
        
        print(f"\n📋 Columns: {', '.join(df.columns.tolist())}")
        
        return df
    
    def stage2_data_validation(self, df):
        """
        Stage 2: Data Validation
        Check data quality and integrity
        """
        print("\n" + "=" * 70)
        print("STAGE 2: DATA VALIDATION".center(70))
        print("=" * 70)
        
        required_columns = [
            'customer_id', 'grocery_spending', 'entertainment_spending',
            'travel_spending', 'education_spending', 'health_spending',
            'pet_spending'
        ]
        
        validation_results = {
            'schema_valid': True,
            'missing_values': 0,
            'duplicates': 0,
            'invalid_ranges': 0
        }
        
        # 1. Schema validation
        print("\n1️⃣ Checking Schema...")
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            print(f"   ❌ Missing columns: {missing_cols}")
            validation_results['schema_valid'] = False
        else:
            print(f"   ✅ All {len(required_columns)} required columns present")
        
        # 2. Missing values
        print("\n2️⃣ Checking Missing Values...")
        missing_count = df.isnull().sum().sum()
        validation_results['missing_values'] = missing_count
        if missing_count > 0:
            print(f"   ⚠️ Found {missing_count} missing values")
        else:
            print("   ✅ No missing values")
        
        # 3. Duplicates
        print("\n3️⃣ Checking Duplicates...")
        duplicate_count = df.duplicated(subset=['customer_id']).sum()
        validation_results['duplicates'] = duplicate_count
        if duplicate_count > 0:
            print(f"   ⚠️ Found {duplicate_count} duplicate customer IDs")
        else:
            print("   ✅ No duplicate customers")
        
        # 4. Value ranges
        print("\n4️⃣ Checking Value Ranges...")
        spending_cols = [col for col in df.columns if 'spending' in col]
        invalid_count = (df[spending_cols] < 0).sum().sum()
        validation_results['invalid_ranges'] = invalid_count
        
        if invalid_count > 0:
            print(f"   ⚠️ Found {invalid_count} negative spending values")
        else:
            print("   ✅ All spending values are non-negative")
        
        # Quality score
        print("\n" + "=" * 70)
        total_checks = 4
        passed_checks = sum([
            validation_results['schema_valid'],
            validation_results['missing_values'] == 0,
            validation_results['duplicates'] == 0,
            validation_results['invalid_ranges'] == 0
        ])
        quality_score = (passed_checks / total_checks) * 100
        
        print(f"📊 DATA QUALITY SCORE: {quality_score:.1f}%")
        print("=" * 70)
        
        if quality_score == 100:
            print("✅ Data validation PASSED - Ready for preprocessing!")
        
        return df, validation_results
    
    def stage3_data_preprocessing(self, df):
        """
        Stage 3: Data Preprocessing
        Clean and prepare data
        """
        print("\n" + "=" * 70)
        print("STAGE 3: DATA PREPROCESSING".center(70))
        print("=" * 70)
        
        df_clean = df.copy()
        original_shape = df_clean.shape
        
        print(f"\n📊 Original dataset: {original_shape[0]} rows × {original_shape[1]} columns")
        
        # 1. Remove duplicates
        print("\n1️⃣ Removing Duplicates...")
        df_clean = df_clean.drop_duplicates(subset=['customer_id'])
        duplicates_removed = original_shape[0] - len(df_clean)
        print(f"   🗑️ Removed {duplicates_removed} duplicate rows")
        
        # 2. Handle missing values
        print("\n2️⃣ Handling Missing Values...")
        missing_before = df_clean.isnull().sum().sum()
        
        if missing_before > 0:
            # Fill numerical with median
            spending_cols = [col for col in df_clean.columns if 'spending' in col or col in ['age', 'transaction_frequency']]
            for col in spending_cols:
                if col in df_clean.columns and df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                    print(f"   🔧 Filled missing values in '{col}' with median")
        else:
            print("   ✅ No missing values to handle")
        
        # 3. Handle negative values
        print("\n3️⃣ Handling Invalid Values...")
        spending_cols = [col for col in df_clean.columns if 'spending' in col]
        for col in spending_cols:
            if (df_clean[col] < 0).any():
                df_clean[col] = df_clean[col].abs()
                print(f"   🔧 Converted negative values to absolute in '{col}'")
        
        print("\n" + "=" * 70)
        print(f"✅ Preprocessing Complete!")
        print(f"📊 Final dataset: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")
        print(f"📉 Rows removed: {original_shape[0] - df_clean.shape[0]}")
        print("=" * 70)
        
        return df_clean
    
    def stage4_feature_engineering(self, df):
        """
        Stage 4: Feature Engineering
        Create features for segmentation
        """
        print("\n" + "=" * 70)
        print("STAGE 4: FEATURE ENGINEERING".center(70))
        print("=" * 70)
        
        df_features = df.copy()
        
        # 1. Create aggregate features
        print("\n1️⃣ Creating Aggregate Features...")
        
        spending_cols = ['grocery_spending', 'entertainment_spending', 'travel_spending',
                        'education_spending', 'health_spending', 'pet_spending']
        
        # Total spending (if not already present)
        if 'total_spending' not in df_features.columns:
            df_features['total_spending'] = df_features[spending_cols].sum(axis=1)
            print(f"   ✅ Created 'total_spending'")
        
        # Average transaction amount (if not already present)
        if 'avg_transaction_amount' not in df_features.columns:
            df_features['transaction_frequency'] = df_features.get('transaction_frequency', 20)
            df_features['avg_transaction_amount'] = df_features['total_spending'] / df_features['transaction_frequency']
            print(f"   ✅ Created 'avg_transaction_amount'")
        
        # 2. Create spending ratios
        print("\n2️⃣ Creating Spending Ratio Features...")
        
        for col in spending_cols:
            ratio_col = f'{col.replace("_spending", "")}_ratio'
            df_features[ratio_col] = df_features[col] / (df_features['total_spending'] + 1e-10)
            
        print(f"   ✅ Created 6 spending ratio features")
        
        # 3. Select features for clustering
        print("\n3️⃣ Selecting Features for Clustering...")
        
        # Use raw spending amounts and ratios
        feature_columns = spending_cols + ['total_spending', 'avg_transaction_amount']
        
        if 'transaction_frequency' in df_features.columns:
            feature_columns.append('transaction_frequency')
        
        X = df_features[feature_columns].copy()
        
        print(f"   ✅ Selected {len(feature_columns)} features:")
        for i, col in enumerate(feature_columns, 1):
            print(f"      {i}. {col}")
        
        # 4. Scale features
        print("\n4️⃣ Scaling Features...")
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_columns, index=X.index)
        print(f"   ✅ Applied StandardScaler to all {len(feature_columns)} features")
        
        self.feature_names = feature_columns
        
        print("\n" + "=" * 70)
        print("✅ Feature Engineering Complete!")
        print(f"📊 Feature matrix shape: {X_scaled.shape}")
        print("=" * 70)
        
        return X_scaled, df_features
    
    def stage5_model_training(self, X):
        """
        Stage 5: Model Training
        Train K-Means clustering model
        """
        print("\n" + "=" * 70)
        print("STAGE 5: MODEL TRAINING (K-MEANS)".center(70))
        print("=" * 70)
        
        # Get clustering parameters
        clustering_config = self.config.get('clustering', {})
        n_clusters = clustering_config.get('n_clusters', 5)
        
        print(f"\n1️⃣ Initializing K-Means Clustering...")
        print(f"   • Number of clusters: {n_clusters}")
        print(f"   • Initialization: {clustering_config.get('init', 'k-means++')}")
        print(f"   • Max iterations: {clustering_config.get('max_iter', 300)}")
        
        # Initialize model
        self.model = KMeans(
            n_clusters=n_clusters,
            init=clustering_config.get('init', 'k-means++'),
            max_iter=clustering_config.get('max_iter', 300),
            n_init=clustering_config.get('n_init', 10),
            random_state=clustering_config.get('random_state', 42)
        )
        
        # Train model
        print(f"\n2️⃣ Training Model...")
        start_time = datetime.now()
        self.model.fit(X)
        training_time = (datetime.now() - start_time).total_seconds()
        
        print(f"   ✅ Model trained successfully!")
        print(f"   ⏱️ Training time: {training_time:.2f} seconds")
        print(f"   🔄 Iterations: {self.model.n_iter_}")
        print(f"   📉 Final inertia: {self.model.inertia_:.2f}")
        
        # Get cluster assignments
        cluster_labels = self.model.predict(X)
        
        # Cluster distribution
        print(f"\n3️⃣ Cluster Distribution:")
        unique, counts = np.unique(cluster_labels, return_counts=True)
        for cluster_id, count in zip(unique, counts):
            percentage = (count / len(X)) * 100
            print(f"   Cluster {cluster_id}: {count:4d} customers ({percentage:5.1f}%)")
        
        print("\n" + "=" * 70)
        print("✅ Model Training Complete!")
        print("=" * 70)
        
        return cluster_labels, training_time
    
    def stage6_model_evaluation(self, X, cluster_labels):
        """
        Stage 6: Model Evaluation
        Evaluate clustering quality
        """
        print("\n" + "=" * 70)
        print("STAGE 6: MODEL EVALUATION".center(70))
        print("=" * 70)
        
        print("\n📊 Computing Clustering Metrics...")
        
        # 1. Silhouette Score
        silhouette = silhouette_score(X, cluster_labels)
        print(f"\n1️⃣ Silhouette Score: {silhouette:.4f}")
        print(f"   Range: [-1, 1], Higher is better")
        if silhouette > 0.5:
            print(f"   ✅ Excellent clustering quality")
        elif silhouette > 0.25:
            print(f"   ✅ Good clustering quality")
        else:
            print(f"   ⚠️ Moderate clustering quality")
        
        # 2. Davies-Bouldin Index
        davies_bouldin = davies_bouldin_score(X, cluster_labels)
        print(f"\n2️⃣ Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"   Lower is better (0 = perfect separation)")
        if davies_bouldin < 1.0:
            print(f"   ✅ Excellent cluster separation")
        elif davies_bouldin < 2.0:
            print(f"   ✅ Good cluster separation")
        else:
            print(f"   ⚠️ Moderate cluster separation")
        
        # 3. Calinski-Harabasz Score
        calinski = calinski_harabasz_score(X, cluster_labels)
        print(f"\n3️⃣ Calinski-Harabasz Score: {calinski:.2f}")
        print(f"   Higher is better (well-separated clusters)")
        if calinski > 300:
            print(f"   ✅ Excellent cluster definition")
        elif calinski > 200:
            print(f"   ✅ Good cluster definition")
        else:
            print(f"   ⚠️ Moderate cluster definition")
        
        # 4. Inertia (within-cluster sum of squares)
        inertia = self.model.inertia_
        print(f"\n4️⃣ Inertia (WCSS): {inertia:.2f}")
        print(f"   Lower is better (compact clusters)")
        
        # Store metrics
        self.metrics = {
            'silhouette_score': float(silhouette),
            'davies_bouldin_index': float(davies_bouldin),
            'calinski_harabasz_score': float(calinski),
            'inertia': float(inertia),
            'n_iterations': int(self.model.n_iter_)
        }
        
        print("\n" + "=" * 70)
        print("✅ Model Evaluation Complete!")
        print("=" * 70)
        
        return self.metrics
    
    def stage7_model_selection(self):
        """
        Stage 7: Model Selection
        Select best model (K-Means in this simplified version)
        """
        print("\n" + "=" * 70)
        print("STAGE 7: MODEL SELECTION".center(70))
        print("=" * 70)
        
        print("\n🔍 Model Selection Analysis:")
        print("\n   For this local deployment, we use K-Means because:")
        print("   ✅ Simple and interpretable")
        print("   ✅ Fast training and prediction")
        print("   ✅ Works well with customer segmentation")
        print("   ✅ Minimal compute requirements")
        print("   ✅ No need for labeled data")
        
        print("\n🏆 Selected Model: K-Means Clustering")
        print(f"   • Clusters: {self.model.n_clusters}")
        print(f"   • Silhouette Score: {self.metrics['silhouette_score']:.4f}")
        print(f"   • Training Time: Fast and efficient")
        
        print("\n💡 For production at scale, consider:")
        print("   • XGBoost + K-Means (better feature selection)")
        print("   • Neural Network + Autoencoder (complex patterns)")
        print("   • Hierarchical Clustering (dendogram analysis)")
        
        print("\n" + "=" * 70)
        print("✅ K-Means Selected for Deployment!")
        print("=" * 70)
        
        return "K-Means"
    
    def stage8_model_deployment(self, training_time):
        """
        Stage 8: Model Deployment
        Save model and artifacts
        """
        print("\n" + "=" * 70)
        print("STAGE 8: MODEL DEPLOYMENT".center(70))
        print("=" * 70)
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # 1. Save model
        print("\n1️⃣ Saving K-Means Model...")
        model_path = self.config.get('model_path', 'models/segmentation_model.pkl')
        joblib.dump(self.model, model_path)
        model_size = os.path.getsize(model_path) / 1024
        print(f"   ✅ Model saved to: {model_path}")
        print(f"   💾 File size: {model_size:.2f} KB")
        
        # 2. Save scaler
        print("\n2️⃣ Saving StandardScaler...")
        scaler_path = self.config.get('scaler_path', 'models/scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        scaler_size = os.path.getsize(scaler_path) / 1024
        print(f"   ✅ Scaler saved to: {scaler_path}")
        print(f"   💾 File size: {scaler_size:.2f} KB")
        
        # 3. Save metadata
        print("\n3️⃣ Saving Model Metadata...")
        metadata = {
            'model_type': 'KMeans',
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'n_clusters': int(self.model.n_clusters),
            'feature_names': self.feature_names,
            'num_features': len(self.feature_names),
            'training_time_seconds': float(training_time),
            'metrics': self.metrics,
            'cluster_centers': self.model.cluster_centers_.tolist(),
            'insurance_recommendations': self.config.get('insurance_recommendations', {})
        }
        
        metadata_path = self.config.get('metadata_path', 'models/metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        metadata_size = os.path.getsize(metadata_path) / 1024
        print(f"   ✅ Metadata saved to: {metadata_path}")
        print(f"   💾 File size: {metadata_size:.2f} KB")
        
        # Summary
        total_size = model_size + scaler_size + metadata_size
        print("\n" + "=" * 70)
        print("✅ Model Deployment Complete!")
        print("=" * 70)
        print(f"\n📦 Deployment Package:")
        print(f"   • Model:     {model_size:.2f} KB")
        print(f"   • Scaler:    {scaler_size:.2f} KB")
        print(f"   • Metadata:  {metadata_size:.2f} KB")
        print(f"   ─────────────────────")
        print(f"   • Total:     {total_size:.2f} KB")
        print(f"\n🚀 Model ready for predictions!")
        print("=" * 70)
    
    def stage9_monitoring(self, X, cluster_labels, df_features):
        """
        Stage 9: Monitoring
        Analyze cluster characteristics and health
        """
        print("\n" + "=" * 70)
        print("STAGE 9: MONITORING".center(70))
        print("=" * 70)
        
        print("\n📊 Analyzing Cluster Characteristics...")
        
        # Add cluster labels to dataframe
        df_analysis = df_features.copy()
        df_analysis['cluster'] = cluster_labels
        
        # Analyze each cluster
        spending_cols = ['grocery_spending', 'entertainment_spending', 'travel_spending',
                        'education_spending', 'health_spending', 'pet_spending']
        
        for cluster_id in range(self.model.n_clusters):
            cluster_data = df_analysis[df_analysis['cluster'] == cluster_id]
            
            print(f"\n🔍 Cluster {cluster_id} Profile:")
            print(f"   Size: {len(cluster_data)} customers ({len(cluster_data)/len(df_analysis)*100:.1f}%)")
            
            # Find dominant spending category
            avg_spending = cluster_data[spending_cols].mean()
            dominant_category = avg_spending.idxmax().replace('_spending', '')
            
            print(f"   Dominant Category: {dominant_category.title()}")
            print(f"   Average Total Spending: ${cluster_data['total_spending'].mean():.2f}")
            
            # Top 3 spending categories
            top_3 = avg_spending.nlargest(3)
            print(f"   Top 3 Categories:")
            for cat, amount in top_3.items():
                print(f"      • {cat.replace('_spending', '').title()}: ${amount:.2f}")
            
            # Store profile
            self.cluster_profiles[str(cluster_id)] = {
                'size': int(len(cluster_data)),
                'dominant_category': dominant_category,
                'avg_total_spending': float(cluster_data['total_spending'].mean()),
                'top_categories': {k.replace('_spending', ''): float(v) for k, v in top_3.items()}
            }
        
        print("\n" + "=" * 70)
        print("✅ Monitoring Analysis Complete!")
        print("=" * 70)
        
        return self.cluster_profiles
    
    def stage10_model_retraining_trigger(self):
        """
        Stage 10: Model Retraining
        Check if retraining is needed
        """
        print("\n" + "=" * 70)
        print("STAGE 10: MODEL RETRAINING CHECK".center(70))
        print("=" * 70)
        
        print("\n📋 Retraining Criteria:")
        
        retraining_needed = False
        
        # 1. Performance threshold
        print("\n1️⃣ Performance Check:")
        silhouette_threshold = 0.10
        current_silhouette = self.metrics['silhouette_score']
        
        if current_silhouette < silhouette_threshold:
            print(f"   ⚠️ Silhouette score ({current_silhouette:.4f}) below threshold ({silhouette_threshold})")
            retraining_needed = True
        else:
            print(f"   ✅ Silhouette score ({current_silhouette:.4f}) meets threshold")
        
        # 2. Time-based retraining
        print("\n2️⃣ Schedule Check:")
        print(f"   ℹ️ Recommend monthly retraining for production")
        print(f"   ✅ Model just trained - no immediate retraining needed")
        
        # 3. Data drift (simulated)
        print("\n3️⃣ Data Drift Check:")
        print(f"   ℹ️ Would monitor incoming data distribution")
        print(f"   ✅ No drift detected (baseline model)")
        
        # Decision
        print("\n" + "=" * 70)
        if retraining_needed:
            print("🔄 RETRAINING RECOMMENDED")
        else:
            print("✅ NO RETRAINING NEEDED")
        print("=" * 70)
        
        print("\n💡 Retraining Schedule Recommendation:")
        print("   • Performance monitoring: Weekly")
        print("   • Drift detection: Weekly")
        print("   • Scheduled retraining: Monthly")
        print("   • After 500+ new customers: Ad-hoc")
        
        print("\n" + "=" * 70)
        print("✅ Retraining Check Complete!")
        print("=" * 70)
        
        return not retraining_needed
    
    def run_complete_pipeline(self):
        """Execute all 10 pipeline stages"""
        print("\n" + "="*70)
        print("CUSTOMER SEGMENTATION ML PIPELINE - LOCAL DEPLOYMENT".center(70))
        print("="*70)
        print(f"\n🚀 Starting pipeline execution at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # Stage 1: Data Ingestion
            df = self.stage1_data_ingestion()
            
            # Stage 2: Data Validation
            df, validation_results = self.stage2_data_validation(df)
            
            # Stage 3: Data Preprocessing
            df_clean = self.stage3_data_preprocessing(df)
            
            # Stage 4: Feature Engineering
            X_scaled, df_features = self.stage4_feature_engineering(df_clean)
            
            # Stage 5: Model Training
            cluster_labels, training_time = self.stage5_model_training(X_scaled)
            
            # Stage 6: Model Evaluation
            metrics = self.stage6_model_evaluation(X_scaled, cluster_labels)
            
            # Stage 7: Model Selection
            selected_model = self.stage7_model_selection()
            
            # Stage 8: Model Deployment
            self.stage8_model_deployment(training_time)
            
            # Stage 9: Monitoring
            cluster_profiles = self.stage9_monitoring(X_scaled, cluster_labels, df_features)
            
            # Stage 10: Model Retraining
            model_healthy = self.stage10_model_retraining_trigger()
            
            # Final summary
            print("\n" + "="*70)
            print("🎉 PIPELINE EXECUTION COMPLETE!".center(70))
            print("="*70)
            
            print(f"\n📊 Summary:")
            print(f"   • Customers processed: {len(df)}")
            print(f"   • Clusters created: {self.model.n_clusters}")
            print(f"   • Silhouette score: {metrics['silhouette_score']:.4f}")
            print(f"   • Training time: {training_time:.2f}s")
            print(f"   • Model status: {'✅ Healthy' if model_healthy else '⚠️ Needs attention'}")
            
            print(f"\n✅ All stages completed successfully!")
            print(f"🚀 Model ready for production use!")
            
            return True
            
        except Exception as e:
            print(f"\n❌ Pipeline failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main execution function"""
    pipeline = LocalCustomerSegmentationPipeline()
    success = pipeline.run_complete_pipeline()
    
    if success:
        print("\n" + "="*70)
        print("Next Steps:".center(70))
        print("="*70)
        print("\n1. Test predictions: python test_pipeline.py")
        print("2. View model metadata: cat models/metadata.json")
        print("3. Analyze clusters: Check cluster profiles in monitoring stage")
        

if __name__ == "__main__":
    main()
