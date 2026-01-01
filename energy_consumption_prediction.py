"""
Energy Consumption Prediction - Machine Learning Project
Author: Chenennaoui Yassine
Date: 2026
Description: Predicts household energy consumption using machine learning
Dataset: Household Energy Consumption from Kaggle
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

class EnergyConsumptionPredictor:
    """Main class for energy consumption prediction"""
    
    def __init__(self, data_path):
        """Initialize with dataset path"""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names = None
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        print("=" * 60)
        print("STEP 1: LOADING DATA")
        print("=" * 60)
        
        # Load the CSV file
        self.df = pd.read_csv(self.data_path)
        
        print(f"\n✓ Data loaded successfully!")
        print(f"  - Total rows: {len(self.df)}")
        print(f"  - Total columns: {len(self.df.columns)}")
        
        print("\n📊 First 5 rows of data:")
        print(self.df.head())
        
        print("\n📋 Column names and types:")
        print(self.df.dtypes)
        
        print("\n📈 Basic statistics:")
        print(self.df.describe())
        
        print("\n🔍 Checking for missing values:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("  ✓ No missing values found!")
        else:
            print(missing[missing > 0])
        
        return self
    
    def feature_engineering(self):
        """Create additional features from the Date column"""
        print("\n" + "=" * 60)
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 60)
        
        # Convert Date to datetime
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        
        # Extract date features
        self.df['Day_of_Week'] = self.df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Day_of_Month'] = self.df['Date'].dt.day
        self.df['Is_Weekend'] = (self.df['Day_of_Week'] >= 5).astype(int)
        
        # Create season feature
        self.df['Season'] = self.df['Month'].apply(self._get_season)
        
        print("\n✓ Created new features:")
        print("  - Day_of_Week (0-6)")
        print("  - Month (1-12)")
        print("  - Day_of_Month (1-31)")
        print("  - Is_Weekend (0/1)")
        print("  - Season (1-4)")
        
        print("\n📊 Updated dataset shape:", self.df.shape)
        print("\nSample with new features:")
        print(self.df[['Date', 'Day_of_Week', 'Month', 'Is_Weekend', 'Season']].head())

        # Convert Has_AC from Yes/No to 1/0 if needed
        if self.df['Has_AC'].dtype == object:
            self.df['Has_AC'] = self.df['Has_AC'].map({'Yes': 1, 'No': 0})
        
        return self
    
    def _get_season(self, month):
        """Convert month to season (1=Winter, 2=Spring, 3=Summer, 4=Fall)"""
        if month in [12, 1, 2]:
            return 1  # Winter
        elif month in [3, 4, 5]:
            return 2  # Spring
        elif month in [6, 7, 8]:
            return 3  # Summer
        else:
            return 4  # Fall
    
    def explore_data(self):
        """Explore and visualize the data"""
        print("\n" + "=" * 60)
        print("STEP 3: DATA EXPLORATION & VISUALIZATION")
        print("=" * 60)
        
        # Create visualizations
        self._create_visualizations()
        
        return self
    
    def _create_visualizations(self):
        """Create exploratory visualizations"""
        print("\n📊 Creating visualizations...")
        
        # Figure 1: Energy Consumption Distribution
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Distribution
        axes[0, 0].hist(self.df['Energy_Consumption_kWh'], bins=50, 
                        edgecolor='black', alpha=0.7, color='steelblue')
        axes[0, 0].set_xlabel('Energy Consumption (kWh)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Energy Consumption')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Box plot
        axes[0, 1].boxplot(self.df['Energy_Consumption_kWh'])
        axes[0, 1].set_ylabel('Energy Consumption (kWh)')
        axes[0, 1].set_title('Box Plot of Energy Consumption')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Energy by Temperature
        axes[1, 0].scatter(self.df['Avg_Temperature_C'], 
                          self.df['Energy_Consumption_kWh'],
                          alpha=0.5, edgecolors='k', linewidth=0.5)
        axes[1, 0].set_xlabel('Average Temperature (°C)')
        axes[1, 0].set_ylabel('Energy Consumption (kWh)')
        axes[1, 0].set_title('Energy Consumption vs Temperature')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Energy by Household Size
        household_avg = self.df.groupby('Household_Size')['Energy_Consumption_kWh'].mean()
        axes[1, 1].bar(household_avg.index, household_avg.values, 
                       color='coral', edgecolor='black')
        axes[1, 1].set_xlabel('Household Size')
        axes[1, 1].set_ylabel('Average Energy Consumption (kWh)')
        axes[1, 1].set_title('Average Energy by Household Size')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('data_distribution.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: data_distribution.png")
        plt.show()
        
        # Figure 2: Correlation heatmap
        plt.figure(figsize=(10, 8))
        
        # Select relevant numeric columns for correlation
        corr_cols = ['Energy_Consumption_kWh', 'Household_Size', 
                     'Avg_Temperature_C', 'Has_AC', 'Peak_Hours_Usage_kWh',
                     'Day_of_Week', 'Month', 'Is_Weekend', 'Season']
        
        correlation = self.df[corr_cols].corr()
        
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, 
                   fmt='.2f', square=True, linewidths=1)
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: correlation_heatmap.png")
        plt.show()
        
        # Figure 3: Additional insights
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Energy by AC status
        ac_comparison = self.df.groupby('Has_AC')['Energy_Consumption_kWh'].mean()
        axes[0].bar(['No AC', 'Has AC'], ac_comparison.values, 
                    color=['lightblue', 'orange'], edgecolor='black')
        axes[0].set_ylabel('Average Energy Consumption (kWh)')
        axes[0].set_title('Energy Consumption: With vs Without AC')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Energy by Weekend vs Weekday
        weekend_comparison = self.df.groupby('Is_Weekend')['Energy_Consumption_kWh'].mean()
        axes[1].bar(['Weekday', 'Weekend'], weekend_comparison.values,
                    color=['lightgreen', 'salmon'], edgecolor='black')
        axes[1].set_ylabel('Average Energy Consumption (kWh)')
        axes[1].set_title('Energy Consumption: Weekday vs Weekend')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('energy_insights.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: energy_insights.png")
        plt.show()
    
    def prepare_data(self):
        """Prepare data for training"""
        print("\n" + "=" * 60)
        print("STEP 4: DATA PREPARATION")
        print("=" * 60)
        
        # Define features (X) and target (y)
        self.feature_names = ['Household_Size', 'Avg_Temperature_C', 'Has_AC', 
                              'Peak_Hours_Usage_kWh', 'Day_of_Week', 'Month', 
                              'Is_Weekend', 'Season']
        
        target = 'Energy_Consumption_kWh'
        
        print(f"\n🎯 Target variable: {target}")
        print(f"📋 Features used ({len(self.feature_names)}):")
        for i, feature in enumerate(self.feature_names, 1):
            print(f"   {i}. {feature}")
        
        X = self.df[self.feature_names]
        y = self.df[target]
        
        print(f"\n📊 Data shape:")
        print(f"  - Features (X): {X.shape}")
        print(f"  - Target (y): {y.shape}")
        
        # Split data: 80% training, 20% testing
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"\n✂️ Data split:")
        print(f"  - Training set: {len(self.X_train)} samples ({len(self.X_train)/len(X)*100:.1f}%)")
        print(f"  - Test set: {len(self.X_test)} samples ({len(self.X_test)/len(X)*100:.1f}%)")
        
        # Scale the features (important for many ML algorithms)
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("\n✓ Features scaled using StandardScaler")
        print("  (This normalizes features to have mean=0 and std=1)")
        
        return self
    
    def train_model(self, model_type='random_forest'):
        """Train the machine learning model"""
        print("\n" + "=" * 60)
        print("STEP 5: MODEL TRAINING")
        print("=" * 60)
        
        print(f"\n🤖 Training {model_type.replace('_', ' ').title()} model...")
        print("⏳ Please wait...")
        
        if model_type == 'linear_regression':
            self.model = LinearRegression()
            print("\n📖 About Linear Regression:")
            print("  - Simple and interpretable model")
            print("  - Assumes linear relationship between features and target")
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            print("\n📖 About Random Forest:")
            print("  - Ensemble of 100 decision trees")
            print("  - Can capture non-linear relationships")
            print("  - Generally more accurate than linear regression")
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train the model
        self.model.fit(self.X_train_scaled, self.y_train)
        
        print("\n✓ Model training complete!")
        
        # Show feature importance for Random Forest
        if model_type == 'random_forest':
            self._show_feature_importance()
        
        return self
    
    def _show_feature_importance(self):
        """Display feature importance for Random Forest"""
        importances = self.model.feature_importances_
        feature_imp = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        print("\n📊 Feature Importance (most to least important):")
        for idx, row in feature_imp.iterrows():
            print(f"  {row['Feature']:<25} {row['Importance']:.4f} {'█' * int(row['Importance']*50)}")
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        plt.barh(feature_imp['Feature'], feature_imp['Importance'], color='teal', edgecolor='black')
        plt.xlabel('Importance Score')
        plt.title('Feature Importance in Random Forest Model', fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("\n  ✓ Saved: feature_importance.png")
        plt.show()
    
    def evaluate_model(self):
        """Evaluate model performance"""
        print("\n" + "=" * 60)
        print("STEP 6: MODEL EVALUATION")
        print("=" * 60)
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train_scaled)
        y_test_pred = self.model.predict(self.X_test_scaled)
        
        # Calculate metrics
        train_mae = mean_absolute_error(self.y_train, y_train_pred)
        test_mae = mean_absolute_error(self.y_test, y_test_pred)
        
        train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
        
        train_r2 = r2_score(self.y_train, y_train_pred)
        test_r2 = r2_score(self.y_test, y_test_pred)
        
        print("\n📊 Model Performance Metrics:")
        print("\n" + "─" * 50)
        print("  TRAINING SET:")
        print("─" * 50)
        print(f"    MAE (Mean Absolute Error):  {train_mae:.4f} kWh")
        print(f"    RMSE (Root Mean Sq Error):  {train_rmse:.4f} kWh")
        print(f"    R² Score:                    {train_r2:.4f}")
        
        print("\n" + "─" * 50)
        print("  TEST SET (unseen data):")
        print("─" * 50)
        print(f"    MAE (Mean Absolute Error):  {test_mae:.4f} kWh")
        print(f"    RMSE (Root Mean Sq Error):  {test_rmse:.4f} kWh")
        print(f"    R² Score:                    {test_r2:.4f}")
        
        print("\n💡 What do these metrics mean?")
        print(f"  • MAE: On average, predictions are off by {test_mae:.2f} kWh")
        print(f"  • R² Score: Model explains {test_r2*100:.1f}% of variance in energy consumption")
        print(f"  • Higher R² (closer to 1.0) = Better model")
        
        # Visualize predictions
        self._plot_predictions(y_test_pred)
        
        # Show sample predictions
        self._show_sample_predictions(y_test_pred)
        
        return self
    
    def _plot_predictions(self, y_pred):
        """Plot actual vs predicted values"""
        print("\n📈 Creating prediction visualizations...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Actual vs Predicted (perfect prediction line)
        axes[0].scatter(self.y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5, s=50)
        
        # Add perfect prediction line
        min_val = min(self.y_test.min(), y_pred.min())
        max_val = max(self.y_test.max(), y_pred.max())
        axes[0].plot([min_val, max_val], [min_val, max_val], 
                     'r--', lw=2, label='Perfect Prediction')
        
        axes[0].set_xlabel('Actual Energy Consumption (kWh)', fontsize=11)
        axes[0].set_ylabel('Predicted Energy Consumption (kWh)', fontsize=11)
        axes[0].set_title('Actual vs Predicted Values', fontweight='bold', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Residuals (errors)
        residuals = self.y_test - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5, s=50)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Energy Consumption (kWh)', fontsize=11)
        axes[1].set_ylabel('Residuals (Actual - Predicted)', fontsize=11)
        axes[1].set_title('Residual Plot', fontweight='bold', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_predictions.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: model_predictions.png")
        plt.show()
    
    def _show_sample_predictions(self, y_pred):
        """Show sample predictions in a table"""
        print("\n📋 Sample Predictions (first 10 test samples):")
        print("─" * 70)
        print(f"{'Actual (kWh)':<15} {'Predicted (kWh)':<18} {'Error (kWh)':<15} {'% Error':<10}")
        print("─" * 70)
        
        for i in range(min(10, len(self.y_test))):
            actual = self.y_test.iloc[i]
            predicted = y_pred[i]
            error = actual - predicted
            pct_error = (abs(error) / actual) * 100
            
            print(f"{actual:<15.2f} {predicted:<18.2f} {error:<15.2f} {pct_error:<10.1f}%")
        
        print("─" * 70)
    
    def predict_new_data(self, new_data_dict):
        """Make predictions on new data
        
        Example:
        new_data = {
            'Household_Size': [4],
            'Avg_Temperature_C': [25.5],
            'Has_AC': [1],
            'Peak_Hours_Usage_kWh': [8.2],
            'Day_of_Week': [2],
            'Month': [7],
            'Is_Weekend': [0],
            'Season': [3]
        }
        """
        print("\n" + "=" * 60)
        print("MAKING NEW PREDICTIONS")
        print("=" * 60)
        
        # Create DataFrame from input
        new_data = pd.DataFrame(new_data_dict)
        
        print("\n📥 Input data:")
        print(new_data.T)
        
        # Scale the new data
        new_data_scaled = self.scaler.transform(new_data)
        
        # Make predictions
        predictions = self.model.predict(new_data_scaled)
        
        print("\n🔮 Predictions:")
        for i, pred in enumerate(predictions):
            print(f"  Sample {i+1}: {pred:.2f} kWh")
        
        return predictions


def main():
    """Main function to run the entire pipeline"""
    print("\n" + "=" * 70)
    print("⚡" * 35)
    print("     ENERGY CONSUMPTION PREDICTION - MACHINE LEARNING PROJECT")
    print("⚡" * 35)
    print("=" * 70)
    
    # Initialize predictor with your dataset
    predictor = EnergyConsumptionPredictor('household_energy_consumption.csv')
    
    # Execute the complete ML pipeline
    try:
        # Step 1: Load data
        predictor.load_data()
        
        # Step 2: Feature engineering
        predictor.feature_engineering()
        
        # Step 3: Explore data
        predictor.explore_data()
        
        # Step 4: Prepare data
        predictor.prepare_data()
        
        # Step 5: Train model (try 'random_forest' or 'linear_regression')
        predictor.train_model(model_type='random_forest')
        
        # Step 6: Evaluate model
        predictor.evaluate_model()
        
        # Optional: Make a prediction on new data
        print("\n" + "=" * 60)
        print("EXAMPLE: PREDICTING NEW HOUSEHOLD")
        print("=" * 60)
        
        new_household = {
            'Household_Size': [4],
            'Avg_Temperature_C': [28.0],
            'Has_AC': [1],
            'Peak_Hours_Usage_kWh': [7.5],
            'Day_of_Week': [3],  # Thursday
            'Month': [7],  # July
            'Is_Weekend': [0],
            'Season': [3]  # Summer
        }
        
        predictor.predict_new_data(new_household)
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        print("\nPlease check:")
        print("  1. CSV file is in the same directory")
        print("  2. CSV filename matches 'household_energy_consumption.csv'")
        print("  3. All required columns are present")
        return
    
    print("\n" + "=" * 70)
    print("✅ PROJECT EXECUTION COMPLETE!")
    print("=" * 70)
    print("\n📊 Generated files:")
    print("  • data_distribution.png - Data exploration visualizations")
    print("  • correlation_heatmap.png - Feature correlation analysis")
    print("  • energy_insights.png - AC and weekend usage patterns")
    print("  • feature_importance.png - Most important features")
    print("  • model_predictions.png - Model performance visualization")
    
    print("\n🎯 Next steps:")
    print("  1. Review the visualizations")
    print("  2. Check model performance metrics")
    print("  3. Try different models (change 'random_forest' to 'linear_regression')")
    print("  4. Push your project to GitHub!")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()