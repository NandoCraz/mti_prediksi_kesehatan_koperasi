"""
ML Koperasi - Health Prediction
Prediksi Kesehatan Koperasi menggunakan Random Forest & XGBoost
"""

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# 2. CONFIGURATION
CSV_CONFIG = {
    'file_path': 'data_koperasi.csv', 
    'encoding': 'utf-8'
}

HEALTH_CRITERIA = {
    'roa_threshold': 5,        # ROA > 5%
    'der_threshold': 2,         # DER < 2
    'margin_threshold': 10,     # Profit Margin > 10%
    'min_criteria': 3           # Minimal 3 dari 4 kriteria
}

# 3. LOAD DATA FROM CSV
def load_data_from_csv():
    """Load data dari CSV file"""
    try:
        df = pd.read_csv(
            CSV_CONFIG['file_path'], 
            encoding=CSV_CONFIG['encoding']
        )
        print(f"✓ Data loaded successfully from {CSV_CONFIG['file_path']}")
        print(f"  Columns: {list(df.columns)}")
        return df
    except FileNotFoundError:
        print(f"✗ Error: File '{CSV_CONFIG['file_path']}' not found!")
        print(f"  Please make sure the CSV file is in the same directory as this script.")
        return None
    except Exception as e:
        print(f"✗ Error loading CSV: {str(e)}")
        return None

# 4. DATA PREPROCESSING & FEATURE ENGINEERING
def create_features(df):
    """Create derived features and target variable"""
    
    print("\nCreating features...")
    
    # Create derived features
    df['total_modal'] = df['modal_sendiri'] + df['modal_luar']
    df['der'] = df['modal_luar'] / df['modal_sendiri']
    df['roa'] = (df['shu'] / df['aset']) * 100
    df['profit_margin'] = (df['shu'] / df['volume_usaha']) * 100
    df['aer'] = df['aset'] / df['modal_sendiri']
    df['shu_per_anggota'] = df['shu'] / df['jumlah_anggota_aktif']
    df['volume_per_anggota'] = df['volume_usaha'] / df['jumlah_anggota_aktif']
    
    # Handle infinity and NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    print("✓ Derived features created")
    
    # Create target variable
    def determine_health(row):
        score = 0
        
        # Criteria 1: Positive SHU
        if row['shu'] > 0:
            score += 1
        
        # Criteria 2: ROA > threshold
        if row['roa'] > HEALTH_CRITERIA['roa_threshold']:
            score += 1
        
        # Criteria 3: DER < threshold
        if row['der'] < HEALTH_CRITERIA['der_threshold']:
            score += 1
        
        # Criteria 4: Profit Margin > threshold
        if row['profit_margin'] > HEALTH_CRITERIA['margin_threshold']:
            score += 1
        
        # Final decision
        if score >= HEALTH_CRITERIA['min_criteria']:
            return 1  # SEHAT
        else:
            return 0  # TIDAK_SEHAT
    
    df['status_kesehatan'] = df.apply(determine_health, axis=1)
    
    print("✓ Target variable created")
    
    return df

# 5. EXPLORATORY DATA ANALYSIS
def perform_eda(df):
    """Perform basic exploratory data analysis"""
    
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Basic info
    print("\n1. Dataset Info:")
    print(f"   Total rows: {len(df)}")
    print(f"   Total columns: {len(df.columns)}")
    
    # Missing values
    print("\n2. Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("   No missing values")
    
    # Target distribution
    print("\n3. Target Distribution:")
    target_dist = df['status_kesehatan'].value_counts()
    print(f"   SEHAT (1):       {target_dist.get(1, 0)} ({target_dist.get(1, 0)/len(df)*100:.2f}%)")
    print(f"   TIDAK SEHAT (0): {target_dist.get(0, 0)} ({target_dist.get(0, 0)/len(df)*100:.2f}%)")
    
    # Basic statistics for key features
    print("\n4. Key Features Statistics:")
    key_features = ['modal_sendiri', 'modal_luar', 'aset', 'volume_usaha', 'shu', 'jumlah_anggota_aktif']
    print(df[key_features].describe())
    
    # Derived features statistics
    print("\n5. Derived Features Statistics:")
    derived_features = ['roa', 'der', 'profit_margin', 'shu_per_anggota']
    print(df[derived_features].describe())

# 6. TRAIN MODELS
def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and compare"""
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training {name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"\nResults:")
        print(f"Accuracy:  {results[name]['accuracy']:.4f}")
        print(f"Precision: {results[name]['precision']:.4f}")
        print(f"Recall:    {results[name]['recall']:.4f}")
        print(f"F1-Score:  {results[name]['f1']:.4f}")
        print(f"ROC-AUC:   {results[name]['roc_auc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(results[name]['confusion_matrix'])
    
    return results

# 7. FEATURE IMPORTANCE ANALYSIS
def analyze_feature_importance(model, feature_names, top_n=10):
    """Analyze and display feature importance"""
    
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop {top_n} Most Important Features:")
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    else:
        print("\nThis model doesn't support feature importance analysis")
        return None

# 8. MAIN EXECUTION
def main():
    print("="*60)
    print("ML KOPERASI - HEALTH PREDICTION")
    print("="*60)
    
    # Load data
    print("\n1. Loading data from CSV...")
    df = load_data_from_csv()
    
    if df is None:
        return
    
    print(f"   Data loaded: {len(df)} rows, {len(df.columns)} columns")
    
    # Feature engineering
    print("\n2. Feature Engineering...")
    df = create_features(df)
    
    # Remove NaN
    rows_before = len(df)
    df = df.dropna()
    rows_after = len(df)
    print(f"   Data after cleaning: {rows_after} rows ({rows_before - rows_after} rows removed)")
    
    # EDA
    perform_eda(df)
    
    # Prepare features
    feature_cols = [
        'modal_sendiri', 'modal_luar', 'aset', 'volume_usaha', 
        'shu', 'jumlah_anggota_aktif', 'total_modal', 'der', 
        'roa', 'profit_margin', 'aer', 'shu_per_anggota', 
        'volume_per_anggota', 'KUK'
    ]
    
    X = df[feature_cols]
    y = df['status_kesehatan']
    
    # Split data
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    print("\n3. Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train set: {len(X_train)} samples")
    print(f"   Test set:  {len(X_test)} samples")
    
    # Scale features
    print("\n4. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("   ✓ Features scaled using StandardScaler")
    
    # Train models
    print("\n5. Training models...")
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Select best model
    best_model_name = max(results, key=lambda x: results[x]['f1'])
    best_model = results[best_model_name]['model']
    
    print(f"\n{'='*60}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"{'='*60}")
    print(f"Accuracy:  {results[best_model_name]['accuracy']:.4f}")
    print(f"Precision: {results[best_model_name]['precision']:.4f}")
    print(f"Recall:    {results[best_model_name]['recall']:.4f}")
    print(f"F1-Score:  {results[best_model_name]['f1']:.4f}")
    print(f"ROC-AUC:   {results[best_model_name]['roc_auc']:.4f}")
    
    # Feature importance
    print(f"\n{'='*60}")
    print("FEATURE IMPORTANCE ANALYSIS")
    print(f"{'='*60}")
    analyze_feature_importance(best_model, feature_cols)
    
    # Save model
    print(f"\n{'='*60}")
    print("SAVING MODEL")
    print(f"{'='*60}")
    
    # Create models directory if not exists
    os.makedirs('models', exist_ok=True)
    
    print("\n6. Saving model and scaler...")
    joblib.dump(best_model, 'models/model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_cols, 'models/feature_names.pkl')
    joblib.dump(HEALTH_CRITERIA, 'models/health_criteria.pkl')
    
    print("   ✓ Model saved to: models/model.pkl")
    print("   ✓ Scaler saved to: models/scaler.pkl")
    print("   ✓ Feature names saved to: models/feature_names.pkl")
    print("   ✓ Health criteria saved to: models/health_criteria.pkl")
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()