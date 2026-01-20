"""
Quick Start Script - Complete Setup in One Command

This script automates the complete setup:
1. Check/install dependencies
2. Generate sample data
3. Train the model (all 10 pipeline stages)
4. Test predictions
"""

import subprocess
import sys
import os


def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(text.center(70))
    print("=" * 70)


def print_step(step_num, total_steps, description):
    """Print step header"""
    print(f"\n[STEP {step_num}/{total_steps}] {description}")
    print("-" * 70)


def check_dependencies():
    """Check if required packages are installed"""
    print_step(1, 4, "CHECKING DEPENDENCIES")
    
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'joblib': 'joblib'
    }
    
    missing = []
    
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"   ✅ {package_name}")
        except ImportError:
            print(f"   ❌ {package_name} - NOT INSTALLED")
            missing.append(package_name)
    
    if missing:
        print(f"\n⚠️ Missing packages: {', '.join(missing)}")
        print("\n💡 Install with: pip install " + " ".join(missing))
        
        response = input("\n   Install now? (y/n): ")
        if response.lower() == 'y':
            print("\n   Installing packages...")
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
            print("   ✅ Installation complete!")
        else:
            print("\n   ⚠️ Please install manually: pip install -r requirements.txt")
            return False
    else:
        print("\n✅ All dependencies installed!")
    
    return True


def generate_data():
    """Generate sample customer data"""
    print_step(2, 4, "GENERATING SAMPLE DATA")
    
    if os.path.exists('data/customer_spending_train.csv'):
        print("\n📁 Training data already exists")
        response = input("   Regenerate data? (y/n): ")
        if response.lower() != 'y':
            print("   ✅ Using existing data")
            return True
    
    print("\n🔧 Running data generator...")
    try:
        result = subprocess.run([sys.executable, "generate_sample_data.py"], 
                              capture_output=False, text=True)
        if result.returncode == 0:
            print("\n✅ Data generation complete!")
            return True
        else:
            print("\n❌ Data generation failed")
            return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def train_model():
    """Train the segmentation model"""
    print_step(3, 4, "TRAINING MODEL")
    
    if os.path.exists('models/segmentation_model.pkl'):
        print("\n🤖 Model already exists")
        response = input("   Retrain model? (y/n): ")
        if response.lower() != 'y':
            print("   ✅ Using existing model")
            return True
    
    print("\n🎯 Training customer segmentation model...")
    print("   (This will execute all 10 ML pipeline stages)\n")
    
    try:
        result = subprocess.run([sys.executable, "pipeline.py"], 
                              capture_output=False, text=True)
        if result.returncode == 0:
            print("\n✅ Model training complete!")
            return True
        else:
            print("\n❌ Model training failed")
            return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def test_predictions():
    """Test the trained model"""
    print_step(4, 4, "TESTING PREDICTIONS")
    
    print("\n🧪 Running prediction tests...\n")
    
    try:
        result = subprocess.run([sys.executable, "test_pipeline.py"], 
                              capture_output=False, text=True)
        if result.returncode == 0:
            print("\n✅ Prediction test complete!")
            return True
        else:
            print("\n❌ Prediction test failed")
            return False
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return False


def main():
    """Main quick start execution"""
    print_header("CUSTOMER SEGMENTATION - QUICK START")
    print("\n🚀 This script will set up everything automatically")
    print("   It will take approximately 1-2 minutes")
    
    input("\nPress Enter to continue...")
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Setup failed: Missing dependencies")
        return
    
    # Step 2: Generate data
    if not generate_data():
        print("\n❌ Setup failed: Data generation error")
        return
    
    # Step 3: Train model
    if not train_model():
        print("\n❌ Setup failed: Model training error")
        return
    
    # Step 4: Test predictions
    if not test_predictions():
        print("\n❌ Setup failed: Prediction test error")
        return
    
    # Success!
    print_header("✅ SETUP COMPLETE!")
    
    print("\n🎉 Your customer segmentation pipeline is ready!")
    print("\n📁 Generated Files:")
    print("   • data/customer_spending_train.csv")
    print("   • data/customer_spending_test.csv")
    print("   • data/api_test_samples.csv")
    print("   • models/segmentation_model.pkl")
    print("   • models/scaler.pkl")
    print("   • models/metadata.json")
    
    print("\n🚀 Next Steps:")
    print("\n   1. View model metadata:")
    print("      cat models/metadata.json")
    
    print("\n   2. Make predictions:")
    print("      python test_pipeline.py")
    
    print("\n   3. Retrain with new data:")
    print("      python pipeline.py")
    
    print("\n   4. Explore the code:")
    print("      • pipeline.py - Complete 10-stage ML pipeline")
    print("      • test_pipeline.py - Prediction and inference")
    print("      • generate_sample_data.py - Data generation")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
