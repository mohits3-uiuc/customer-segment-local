"""
Model Explainability for Customer Segmentation
Provides SHAP-based explanations for cluster assignments
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

class ClusterExplainer:
    """
    Explainability for K-Means clustering using SHAP and custom methods
    """
    
    def __init__(self, model, scaler, feature_names):
        """
        Initialize explainer
        
        Args:
            model: Trained KMeans model
            scaler: Fitted StandardScaler
            feature_names: List of feature names
        """
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.n_clusters = model.n_clusters
    
    def explain_customer(self, customer_data, cluster_id):
        """
        Explain why a customer belongs to a specific cluster
        
        Args:
            customer_data: Customer features (scaled)
            cluster_id: Assigned cluster ID
        
        Returns:
            Dict with explanation components
        """
        # Get cluster center
        cluster_center = self.model.cluster_centers_[cluster_id]
        
        # Calculate feature contributions (difference from center)
        feature_diff = customer_data - cluster_center
        
        # Calculate absolute contributions
        abs_contributions = np.abs(feature_diff)
        
        # Create explanation
        explanation = pd.DataFrame({
            'feature': self.feature_names,
            'customer_value': customer_data,
            'cluster_center': cluster_center,
            'difference': feature_diff,
            'abs_contribution': abs_contributions
        }).sort_values('abs_contribution', ascending=False)
        
        return explanation
    
    def feature_importance_for_cluster(self, X_scaled, cluster_labels, cluster_id):
        """
        Calculate feature importance for a specific cluster
        Uses variance-based method
        
        Args:
            X_scaled: All scaled features
            cluster_labels: Cluster assignments
            cluster_id: Target cluster ID
        
        Returns:
            DataFrame with feature importances
        """
        # Get data points in this cluster
        cluster_mask = cluster_labels == cluster_id
        cluster_data = X_scaled[cluster_mask]
        
        # Calculate variance of each feature within cluster
        feature_variances = np.var(cluster_data, axis=0)
        
        # Lower variance = more important for defining cluster
        # Invert and normalize
        importance_scores = 1 / (feature_variances + 1e-10)
        importance_scores = importance_scores / importance_scores.sum()
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores,
            'variance': feature_variances
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def shap_explanation(self, X_scaled, sample_size=100):
        """
        Generate SHAP values for cluster assignments
        Uses KernelExplainer with distance to cluster centers
        
        Args:
            X_scaled: Scaled feature data
            sample_size: Number of samples for SHAP background
        
        Returns:
            SHAP explainer and values
        """
        # Create a wrapper function that returns distances to assigned cluster
        def model_predict(X):
            """Predict cluster and return negative distance (higher = better fit)"""
            cluster_ids = self.model.predict(X)
            distances = self.model.transform(X)
            
            # Return negative distance to assigned cluster (higher = better)
            result = np.zeros(len(X))
            for i, cluster_id in enumerate(cluster_ids):
                result[i] = -distances[i][cluster_id]
            
            return result
        
        # Sample background data
        if len(X_scaled) > sample_size:
            background_indices = np.random.choice(len(X_scaled), sample_size, replace=False)
            background_data = X_scaled[background_indices]
        else:
            background_data = X_scaled
        
        # Create SHAP explainer
        explainer = shap.KernelExplainer(model_predict, background_data)
        
        return explainer
    
    def plot_feature_importance(self, importance_df, cluster_id, top_n=10):
        """
        Plot feature importance for a cluster
        
        Args:
            importance_df: Feature importance DataFrame
            cluster_id: Cluster ID
            top_n: Number of top features to show
        """
        plt.figure(figsize=(10, 6))
        
        top_features = importance_df.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'].values, color='skyblue', edgecolor='navy')
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Feature Importance for Cluster {cluster_id}', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        return plt
    
    def plot_customer_explanation(self, explanation_df, customer_id, top_n=10):
        """
        Visualize customer-specific explanation
        
        Args:
            explanation_df: Explanation DataFrame
            customer_id: Customer identifier
            top_n: Number of top features to show
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Top contributing features
        top_features = explanation_df.head(top_n)
        
        ax1.barh(range(len(top_features)), top_features['abs_contribution'].values, 
                 color='coral', edgecolor='darkred')
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features['feature'].values)
        ax1.set_xlabel('Absolute Contribution', fontsize=12)
        ax1.set_ylabel('Feature', fontsize=12)
        ax1.set_title(f'Top {top_n} Features Defining Customer {customer_id}', 
                     fontsize=14, fontweight='bold')
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Feature values comparison
        x_pos = np.arange(len(top_features))
        width = 0.35
        
        ax2.bar(x_pos - width/2, top_features['customer_value'].values, 
               width, label='Customer', color='steelblue', edgecolor='navy')
        ax2.bar(x_pos + width/2, top_features['cluster_center'].values, 
               width, label='Cluster Center', color='lightcoral', edgecolor='darkred')
        
        ax2.set_xlabel('Feature', fontsize=12)
        ax2.set_ylabel('Scaled Value', fontsize=12)
        ax2.set_title(f'Customer vs Cluster Center Comparison', 
                     fontsize=14, fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(top_features['feature'].values, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def generate_text_explanation(self, explanation_df, cluster_id, customer_id, top_n=5):
        """
        Generate human-readable text explanation
        
        Args:
            explanation_df: Explanation DataFrame
            cluster_id: Cluster ID
            customer_id: Customer identifier
            top_n: Number of top features to explain
        
        Returns:
            String explanation
        """
        top_features = explanation_df.head(top_n)
        
        explanation_text = [
            f"{'=' * 80}",
            f"EXPLANATION FOR CUSTOMER {customer_id}",
            f"{'=' * 80}",
            f"\nAssigned Cluster: {cluster_id}",
            f"\nTop {top_n} Defining Features:",
            ""
        ]
        
        for idx, row in top_features.iterrows():
            direction = "higher" if row['difference'] > 0 else "lower"
            explanation_text.append(
                f"  {idx + 1}. {row['feature']}:"
            )
            explanation_text.append(
                f"     Customer value: {row['customer_value']:.3f}"
            )
            explanation_text.append(
                f"     Cluster average: {row['cluster_center']:.3f}"
            )
            explanation_text.append(
                f"     → Customer is {direction} than cluster average by {abs(row['difference']):.3f}"
            )
            explanation_text.append("")
        
        explanation_text.append(f"{'=' * 80}")
        
        return '\n'.join(explanation_text)
    
    def compare_clusters(self, cluster_id_1, cluster_id_2):
        """
        Compare two clusters to understand differences
        
        Args:
            cluster_id_1: First cluster ID
            cluster_id_2: Second cluster ID
        
        Returns:
            DataFrame with comparison
        """
        center_1 = self.model.cluster_centers_[cluster_id_1]
        center_2 = self.model.cluster_centers_[cluster_id_2]
        
        comparison = pd.DataFrame({
            'feature': self.feature_names,
            f'cluster_{cluster_id_1}_center': center_1,
            f'cluster_{cluster_id_2}_center': center_2,
            'difference': center_1 - center_2,
            'abs_difference': np.abs(center_1 - center_2)
        }).sort_values('abs_difference', ascending=False)
        
        return comparison
    
    def plot_cluster_comparison(self, comparison_df, cluster_id_1, cluster_id_2, top_n=10):
        """
        Visualize cluster comparison
        
        Args:
            comparison_df: Comparison DataFrame
            cluster_id_1: First cluster ID
            cluster_id_2: Second cluster ID
            top_n: Number of features to show
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        top_diffs = comparison_df.head(top_n)
        
        # Difference magnitude
        ax1.barh(range(len(top_diffs)), top_diffs['abs_difference'].values, 
                color='mediumpurple', edgecolor='indigo')
        ax1.set_yticks(range(len(top_diffs)))
        ax1.set_yticklabels(top_diffs['feature'].values)
        ax1.set_xlabel('Absolute Difference', fontsize=12)
        ax1.set_ylabel('Feature', fontsize=12)
        ax1.set_title(f'Top Differences: Cluster {cluster_id_1} vs {cluster_id_2}', 
                     fontsize=14, fontweight='bold')
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Side-by-side comparison
        x_pos = np.arange(len(top_diffs))
        width = 0.35
        
        ax2.bar(x_pos - width/2, top_diffs[f'cluster_{cluster_id_1}_center'].values, 
               width, label=f'Cluster {cluster_id_1}', color='steelblue', edgecolor='navy')
        ax2.bar(x_pos + width/2, top_diffs[f'cluster_{cluster_id_2}_center'].values, 
               width, label=f'Cluster {cluster_id_2}', color='coral', edgecolor='darkred')
        
        ax2.set_xlabel('Feature', fontsize=12)
        ax2.set_ylabel('Scaled Value', fontsize=12)
        ax2.set_title('Cluster Centers Comparison', fontsize=14, fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(top_diffs['feature'].values, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig


class LIMEClusterExplainer:
    """
    LIME-like local explanations for cluster assignments
    Uses perturbation-based approach
    """
    
    def __init__(self, model, scaler, feature_names):
        """
        Initialize LIME explainer
        
        Args:
            model: Trained KMeans model
            scaler: Fitted StandardScaler
            feature_names: List of feature names
        """
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
    
    def explain_instance(self, instance, n_samples=1000):
        """
        Generate LIME-style explanation by perturbing features
        
        Args:
            instance: Single customer data (scaled)
            n_samples: Number of perturbed samples to generate
        
        Returns:
            Feature importance for this instance
        """
        # Get original prediction
        original_cluster = self.model.predict(instance.reshape(1, -1))[0]
        
        # Generate perturbations (add noise)
        perturbations = np.random.normal(0, 0.1, size=(n_samples, len(instance)))
        perturbed_instances = instance + perturbations
        
        # Predict on perturbed instances
        perturbed_predictions = self.model.predict(perturbed_instances)
        
        # Calculate how often perturbations change the cluster
        cluster_stability = (perturbed_predictions == original_cluster).mean()
        
        # For each feature, measure impact of perturbation
        feature_impacts = []
        for i in range(len(instance)):
            # Perturb only this feature
            single_perturbations = instance.copy().reshape(1, -1).repeat(100, axis=0)
            single_perturbations[:, i] += np.random.normal(0, 0.1, 100)
            
            # Check cluster changes
            predictions = self.model.predict(single_perturbations)
            stability = (predictions == original_cluster).mean()
            impact = 1 - stability  # Higher impact = less stable
            
            feature_impacts.append(impact)
        
        # Create explanation DataFrame
        explanation = pd.DataFrame({
            'feature': self.feature_names,
            'impact': feature_impacts,
            'value': instance
        }).sort_values('impact', ascending=False)
        
        return explanation, cluster_stability


if __name__ == "__main__":
    print("Model Explainability Module")
    print("Import this module: from explainability import ClusterExplainer, LIMEClusterExplainer")
