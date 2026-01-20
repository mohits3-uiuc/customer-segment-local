"""
Data Drift Detection for Customer Segmentation
Monitors distribution changes between training and production data
"""

import pandas as pd
import numpy as np
from scipy import stats
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

class DataDriftDetector:
    """
    Detects data drift between training and production datasets
    Uses multiple statistical tests to identify distribution changes
    """
    
    def __init__(self, reference_data=None, feature_cols=None, threshold=0.05):
        """
        Initialize drift detector
        
        Args:
            reference_data: Training/reference dataset (DataFrame)
            feature_cols: List of feature columns to monitor
            threshold: P-value threshold for drift detection (default: 0.05)
        """
        self.reference_data = reference_data
        self.feature_cols = feature_cols
        self.threshold = threshold
        self.reference_stats = None
        
        if reference_data is not None and feature_cols is not None:
            self._compute_reference_stats()
    
    def _compute_reference_stats(self):
        """Compute statistics for reference data"""
        self.reference_stats = {}
        
        for col in self.feature_cols:
            self.reference_stats[col] = {
                'mean': self.reference_data[col].mean(),
                'std': self.reference_data[col].std(),
                'min': self.reference_data[col].min(),
                'max': self.reference_data[col].max(),
                'median': self.reference_data[col].median(),
                'q25': self.reference_data[col].quantile(0.25),
                'q75': self.reference_data[col].quantile(0.75),
                'skewness': self.reference_data[col].skew(),
                'kurtosis': self.reference_data[col].kurtosis()
            }
    
    def kolmogorov_smirnov_test(self, reference, current, feature_name):
        """
        Kolmogorov-Smirnov test for distribution comparison
        
        Args:
            reference: Reference data for feature
            current: Current data for feature
            feature_name: Name of the feature
        
        Returns:
            Dict with test results
        """
        statistic, p_value = stats.ks_2samp(reference, current)
        
        return {
            'feature': feature_name,
            'test': 'Kolmogorov-Smirnov',
            'statistic': float(statistic),
            'p_value': float(p_value),
            'drift_detected': p_value < self.threshold,
            'threshold': self.threshold
        }
    
    def wasserstein_distance(self, reference, current, feature_name):
        """
        Wasserstein distance (Earth Mover's Distance)
        Measures the minimum "work" required to transform one distribution to another
        
        Args:
            reference: Reference data for feature
            current: Current data for feature
            feature_name: Name of the feature
        
        Returns:
            Dict with distance results
        """
        distance = stats.wasserstein_distance(reference, current)
        
        # Normalize by reference std for interpretability
        ref_std = reference.std()
        normalized_distance = distance / ref_std if ref_std > 0 else distance
        
        # Consider drift if normalized distance > 0.1 (10% of std)
        drift_detected = normalized_distance > 0.1
        
        return {
            'feature': feature_name,
            'test': 'Wasserstein Distance',
            'distance': float(distance),
            'normalized_distance': float(normalized_distance),
            'drift_detected': drift_detected,
            'threshold': 0.1
        }
    
    def population_stability_index(self, reference, current, feature_name, bins=10):
        """
        Population Stability Index (PSI)
        Measures the shift in population distribution
        
        PSI Interpretation:
        - PSI < 0.1: No significant change
        - 0.1 <= PSI < 0.2: Moderate change
        - PSI >= 0.2: Significant change (drift)
        
        Args:
            reference: Reference data for feature
            current: Current data for feature
            feature_name: Name of the feature
            bins: Number of bins for discretization
        
        Returns:
            Dict with PSI results
        """
        # Create bins based on reference data
        try:
            _, bin_edges = pd.cut(reference, bins=bins, retbins=True, duplicates='drop')
        except:
            # If can't create bins, use quantiles
            bin_edges = reference.quantile(np.linspace(0, 1, bins + 1)).values
        
        # Calculate distributions
        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        curr_counts, _ = np.histogram(current, bins=bin_edges)
        
        # Convert to percentages (avoid division by zero)
        ref_percents = (ref_counts / len(reference)) + 1e-10
        curr_percents = (curr_counts / len(current)) + 1e-10
        
        # Calculate PSI
        psi_values = (curr_percents - ref_percents) * np.log(curr_percents / ref_percents)
        psi = np.sum(psi_values)
        
        # Determine severity
        if psi < 0.1:
            severity = 'No Change'
        elif psi < 0.2:
            severity = 'Moderate Change'
        else:
            severity = 'Significant Change (Drift)'
        
        return {
            'feature': feature_name,
            'test': 'Population Stability Index',
            'psi': float(psi),
            'severity': severity,
            'drift_detected': psi >= 0.2,
            'threshold': 0.2
        }
    
    def detect_drift(self, current_data, detailed=True):
        """
        Comprehensive drift detection
        
        Args:
            current_data: Current/production dataset (DataFrame)
            detailed: Return detailed results for all tests
        
        Returns:
            Dict with drift detection results
        """
        if self.reference_data is None or self.feature_cols is None:
            raise ValueError("Reference data and feature columns must be set")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'n_features': len(self.feature_cols),
            'reference_size': len(self.reference_data),
            'current_size': len(current_data),
            'threshold': self.threshold,
            'features_with_drift': [],
            'drift_summary': {},
            'detailed_results': {} if detailed else None
        }
        
        # Test each feature
        for col in self.feature_cols:
            ref_data = self.reference_data[col].values
            curr_data = current_data[col].values
            
            # Run all tests
            ks_result = self.kolmogorov_smirnov_test(ref_data, curr_data, col)
            ws_result = self.wasserstein_distance(ref_data, curr_data, col)
            psi_result = self.population_stability_index(ref_data, curr_data, col)
            
            # Determine if drift detected by any test
            drift_detected = (
                ks_result['drift_detected'] or 
                ws_result['drift_detected'] or 
                psi_result['drift_detected']
            )
            
            if drift_detected:
                results['features_with_drift'].append(col)
            
            # Store detailed results
            if detailed:
                results['detailed_results'][col] = {
                    'drift_detected': drift_detected,
                    'kolmogorov_smirnov': ks_result,
                    'wasserstein_distance': ws_result,
                    'psi': psi_result,
                    'statistics': {
                        'reference': {
                            'mean': float(ref_data.mean()),
                            'std': float(ref_data.std()),
                            'median': float(np.median(ref_data))
                        },
                        'current': {
                            'mean': float(curr_data.mean()),
                            'std': float(curr_data.std()),
                            'median': float(np.median(curr_data))
                        },
                        'mean_shift': float(curr_data.mean() - ref_data.mean()),
                        'mean_shift_pct': float((curr_data.mean() - ref_data.mean()) / ref_data.mean() * 100) if ref_data.mean() != 0 else 0
                    }
                }
        
        # Summary
        results['drift_summary'] = {
            'total_features': len(self.feature_cols),
            'features_with_drift': len(results['features_with_drift']),
            'drift_percentage': (len(results['features_with_drift']) / len(self.feature_cols)) * 100,
            'overall_drift_detected': len(results['features_with_drift']) > 0,
            'severity': self._determine_severity(len(results['features_with_drift']), len(self.feature_cols))
        }
        
        return results
    
    def _determine_severity(self, drift_count, total_features):
        """Determine overall drift severity"""
        drift_pct = (drift_count / total_features) * 100
        
        if drift_pct == 0:
            return 'No Drift'
        elif drift_pct < 20:
            return 'Low'
        elif drift_pct < 50:
            return 'Moderate'
        else:
            return 'High'
    
    def generate_report(self, drift_results):
        """
        Generate human-readable drift report
        
        Args:
            drift_results: Results from detect_drift()
        
        Returns:
            Formatted report string
        """
        report = []
        report.append("=" * 80)
        report.append("DATA DRIFT DETECTION REPORT")
        report.append("=" * 80)
        report.append(f"\nTimestamp: {drift_results['timestamp']}")
        report.append(f"Reference Data Size: {drift_results['reference_size']} samples")
        report.append(f"Current Data Size: {drift_results['current_size']} samples")
        
        summary = drift_results['drift_summary']
        report.append(f"\n{'-' * 80}")
        report.append("SUMMARY")
        report.append(f"{'-' * 80}")
        report.append(f"Total Features Monitored: {summary['total_features']}")
        report.append(f"Features with Drift: {summary['features_with_drift']} ({summary['drift_percentage']:.1f}%)")
        report.append(f"Overall Drift Detected: {'YES ⚠️' if summary['overall_drift_detected'] else 'NO ✅'}")
        report.append(f"Severity: {summary['severity']}")
        
        if drift_results['features_with_drift']:
            report.append(f"\n{'-' * 80}")
            report.append("FEATURES WITH DRIFT")
            report.append(f"{'-' * 80}")
            
            for feature in drift_results['features_with_drift']:
                report.append(f"\n⚠️  {feature.upper()}")
                
                if drift_results['detailed_results']:
                    details = drift_results['detailed_results'][feature]
                    stats = details['statistics']
                    
                    report.append(f"   Mean Shift: {stats['mean_shift']:.2f} ({stats['mean_shift_pct']:.1f}%)")
                    report.append(f"   Reference Mean: {stats['reference']['mean']:.2f}")
                    report.append(f"   Current Mean: {stats['current']['mean']:.2f}")
                    
                    # Show which tests detected drift
                    tests_triggered = []
                    if details['kolmogorov_smirnov']['drift_detected']:
                        tests_triggered.append(f"KS (p={details['kolmogorov_smirnov']['p_value']:.4f})")
                    if details['wasserstein_distance']['drift_detected']:
                        tests_triggered.append(f"Wasserstein (d={details['wasserstein_distance']['normalized_distance']:.4f})")
                    if details['psi']['drift_detected']:
                        tests_triggered.append(f"PSI ({details['psi']['psi']:.4f})")
                    
                    report.append(f"   Tests Triggered: {', '.join(tests_triggered)}")
        else:
            report.append(f"\n✅ No drift detected in any features")
        
        report.append(f"\n{'=' * 80}")
        
        return '\n'.join(report)
    
    def save_results(self, drift_results, filepath='drift_report.json'):
        """Save drift results to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(drift_results, f, indent=2)
        print(f"✅ Drift results saved to: {filepath}")


def quick_drift_check(reference_data, current_data, feature_cols):
    """
    Quick drift check helper function
    
    Args:
        reference_data: Training/reference DataFrame
        current_data: Current/production DataFrame
        feature_cols: List of features to check
    
    Returns:
        Drift detection results
    """
    detector = DataDriftDetector(reference_data, feature_cols)
    results = detector.detect_drift(current_data)
    print(detector.generate_report(results))
    return results


if __name__ == "__main__":
    # Example usage
    print("Data Drift Detection Module")
    print("Import this module to use: from drift_detection import DataDriftDetector")
