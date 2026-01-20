"""
Sample Data Generator for Customer Segmentation

Generates realistic customer spending data for ML pipeline training.
Creates customers with different spending patterns across categories:
- Grocery, Entertainment, Travel, Education, Health, Pet treatments
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os


class CustomerDataGenerator:
    """Generate synthetic customer spending data"""
    
    def __init__(self, n_customers=1500, random_state=42):
        """
        Initialize data generator
        
        Args:
            n_customers: Number of customers to generate
            random_state: Random seed for reproducibility
        """
        self.n_customers = n_customers
        self.random_state = random_state
        np.random.seed(random_state)
        random.seed(random_state)
        
        # Spending categories
        self.categories = [
            'grocery', 'entertainment', 'travel', 
            'education', 'health', 'pet'
        ]
        
        # Customer personas for realistic segmentation
        self.personas = {
            'health_conscious': {
                'health': (200, 800),
                'grocery': (300, 600),
                'pet': (0, 100),
                'travel': (50, 200),
                'entertainment': (50, 200),
                'education': (0, 100)
            },
            'pet_lover': {
                'pet': (300, 900),
                'health': (100, 300),
                'grocery': (200, 400),
                'travel': (50, 150),
                'entertainment': (100, 300),
                'education': (0, 100)
            },
            'frequent_traveler': {
                'travel': (500, 1500),
                'entertainment': (200, 500),
                'grocery': (150, 300),
                'health': (100, 300),
                'pet': (0, 50),
                'education': (0, 200)
            },
            'student': {
                'education': (400, 1200),
                'grocery': (200, 400),
                'entertainment': (100, 300),
                'health': (50, 200),
                'travel': (0, 100),
                'pet': (0, 50)
            },
            'balanced': {
                'grocery': (200, 400),
                'entertainment': (100, 300),
                'travel': (100, 300),
                'education': (50, 200),
                'health': (100, 300),
                'pet': (50, 200)
            }
        }
    
    def generate_customer_id(self, index):
        """Generate unique customer ID"""
        return f"CUST-{index+10000:05d}"
    
    def generate_customer_info(self):
        """Generate basic customer information"""
        ages = np.random.randint(18, 75, self.n_customers)
        incomes = np.random.choice(
            ['Low', 'Medium', 'High'], 
            self.n_customers,
            p=[0.3, 0.5, 0.2]
        )
        states = np.random.choice(
            ['CA', 'NY', 'TX', 'FL', 'IL', 'PA', 'OH', 'MI', 'GA', 'NC'],
            self.n_customers
        )
        
        return ages, incomes, states
    
    def generate_spending_pattern(self, persona_name):
        """Generate spending amounts based on persona"""
        persona = self.personas[persona_name]
        spending = {}
        
        for category in self.categories:
            min_spend, max_spend = persona[category]
            # Add some randomness
            amount = np.random.uniform(min_spend, max_spend)
            spending[f'{category}_spending'] = round(amount, 2)
        
        return spending
    
    def assign_persona(self):
        """Assign personas to customers with realistic distribution"""
        personas = list(self.personas.keys())
        # Realistic distribution: balanced > health > travel > pet > student
        weights = [0.35, 0.25, 0.20, 0.12, 0.08]
        
        return np.random.choice(personas, self.n_customers, p=weights)
    
    def generate_transaction_features(self, spending_dict):
        """Generate additional transaction-based features"""
        total_spending = sum(spending_dict.values())
        
        # Simulate number of transactions
        n_transactions = int(np.random.uniform(5, 50))
        avg_transaction = total_spending / n_transactions if n_transactions > 0 else 0
        
        return {
            'total_spending': round(total_spending, 2),
            'avg_transaction_amount': round(avg_transaction, 2),
            'transaction_frequency': n_transactions
        }
    
    def generate_dataset(self):
        """Generate complete customer dataset"""
        print("=" * 70)
        print("GENERATING CUSTOMER SEGMENTATION DATA".center(70))
        print("=" * 70)
        
        customers = []
        ages, incomes, states = self.generate_customer_info()
        assigned_personas = self.assign_persona()
        
        print(f"\n📊 Generating {self.n_customers} customers...")
        print(f"\n👥 Persona Distribution:")
        persona_counts = pd.Series(assigned_personas).value_counts()
        for persona, count in persona_counts.items():
            print(f"   • {persona:20s}: {count:4d} ({count/self.n_customers*100:.1f}%)")
        
        for i in range(self.n_customers):
            customer_id = self.generate_customer_id(i)
            persona = assigned_personas[i]
            
            # Generate spending pattern
            spending = self.generate_spending_pattern(persona)
            
            # Calculate transaction features
            transaction_features = self.generate_transaction_features(spending)
            
            # Combine all features
            customer_data = {
                'customer_id': customer_id,
                'age': ages[i],
                'income_level': incomes[i],
                'state': states[i],
                **spending,
                **transaction_features,
                'customer_persona': persona  # Ground truth for validation
            }
            
            customers.append(customer_data)
        
        df = pd.DataFrame(customers)
        
        print(f"\n✅ Dataset generated successfully!")
        print(f"   📏 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"   💰 Total spending range: ${df['total_spending'].min():.2f} - ${df['total_spending'].max():.2f}")
        print(f"   📊 Average spending: ${df['total_spending'].mean():.2f}")
        
        return df
    
    def save_train_test_split(self, df, train_path, test_path):
        """Split and save training and test datasets"""
        # Shuffle data
        df_shuffled = df.sample(frac=1, random_state=self.random_state).reset_index(drop=True)
        
        # Split 80-20
        split_idx = int(len(df) * 0.8)
        df_train = df_shuffled[:split_idx]
        df_test = df_shuffled[split_idx:]
        
        # Save files
        os.makedirs(os.path.dirname(train_path), exist_ok=True)
        df_train.to_csv(train_path, index=False)
        df_test.to_csv(test_path, index=False)
        
        print(f"\n💾 Data saved:")
        print(f"   📁 Training: {train_path} ({len(df_train)} records)")
        print(f"   📁 Testing:  {test_path} ({len(df_test)} records)")
        
        return df_train, df_test
    
    def generate_api_test_samples(self, n_samples=10):
        """Generate unlabeled samples for API testing"""
        print(f"\n🔬 Generating {n_samples} API test samples...")
        
        samples = []
        test_personas = np.random.choice(list(self.personas.keys()), n_samples)
        
        for i, persona in enumerate(test_personas):
            customer_id = f"TEST-{i+1:03d}"
            
            # Generate spending
            spending = self.generate_spending_pattern(persona)
            transaction_features = self.generate_transaction_features(spending)
            
            sample = {
                'customer_id': customer_id,
                'age': np.random.randint(18, 75),
                'income_level': np.random.choice(['Low', 'Medium', 'High']),
                'state': np.random.choice(['CA', 'NY', 'TX', 'FL']),
                **spending,
                **transaction_features
            }
            
            samples.append(sample)
        
        df_samples = pd.DataFrame(samples)
        
        # Save to file
        test_path = 'data/api_test_samples.csv'
        df_samples.to_csv(test_path, index=False)
        
        print(f"   ✅ Saved to: {test_path}")
        
        return df_samples


def main():
    """Generate all required datasets"""
    print("\n" + "=" * 70)
    print("CUSTOMER SEGMENTATION - DATA GENERATION".center(70))
    print("=" * 70)
    
    # Initialize generator
    generator = CustomerDataGenerator(n_customers=1500, random_state=42)
    
    # Generate full dataset
    df = generator.generate_dataset()
    
    # Save train/test split
    df_train, df_test = generator.save_train_test_split(
        df,
        train_path='data/customer_spending_train.csv',
        test_path='data/customer_spending_test.csv'
    )
    
    # Generate API test samples
    df_api_test = generator.generate_api_test_samples(n_samples=10)
    
    # Display sample data
    print("\n" + "=" * 70)
    print("SAMPLE DATA PREVIEW".center(70))
    print("=" * 70)
    print("\n📋 First 3 training records:")
    print(df_train.head(3).to_string())
    
    print("\n" + "=" * 70)
    print("✅ DATA GENERATION COMPLETE!".center(70))
    print("=" * 70)
    
    print("\n📁 Generated Files:")
    print("   1. data/customer_spending_train.csv")
    print("   2. data/customer_spending_test.csv")
    print("   3. data/api_test_samples.csv")
    print("\n🚀 Ready for ML pipeline training!")


if __name__ == "__main__":
    main()
