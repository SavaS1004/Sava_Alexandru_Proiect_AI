# ============================================================================
# PROIECT: DETECTAREA FRAUDELOR FINANCIARE PRIN AI
# ============================================================================
# Obiectiv: Construire și comparare modele ML pentru detectarea tranzacțiilor
#           suspecte în seturi de date dezechilibrate
# ============================================================================
import joblib
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import signal
import sys
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, f1_score, auc, precision_score, recall_score,
    average_precision_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb

warnings.filterwarnings('ignore')

# Ctrl+C handler
def signal_handler(sig, frame):
    print('\n🛑 Script oprit!')
    sys.exit(0)
signal.signal(signal.SIGINT, signal_handler)

# Setare stil pentru vizualizări
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

#Creare director pentru imagini si modele
MODEL_DIR = 'Saved_models'
IMG_DIR = 'Images'
os.makedirs(MODEL_DIR, exist_ok=True)

os.makedirs(IMG_DIR, exist_ok=True)

# ============================================================================
# ETAPA 1: COLECTAREA ȘI ÎNCĂRCAREA DATELOR
# ============================================================================

print("=" * 70)
print("ETAPA 1: COLECTAREA ȘI ÎNȚELEGEREA DATELOR")
print("=" * 70)
try:
    df = pd.read_csv("../Data/creditcard.csv")  # Kaggle dataset
except FileNotFoundError:
    print("⚠️ Descarcă dataset-ul de la: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    print("   și plasează 'creditcard.csv' în directorul Data.")
    
print(f"\n📊 Dataset Shape: {df.shape}")
print(f"\n📋 Prime 5 rânduri:\n{df.head()}")
print(f"\n📈 Info Dataset:\n{df.info()}")
print(f"\n📉 Statistici Descriptive:\n{df.describe()}")

# ============================================================================
# EXPLORARE DEZECHILIBRU CLASELOR
# ============================================================================

print("\n" + "=" * 70)
print("ANALIZA DEZECHILIBRULUI CLASELOR")
print("=" * 70)

class_distribution = df['Class'].value_counts()
print(f"\n🔍 Distribuția Claselor:")
print(f"   Non-Fraudă (0): {class_distribution[0]:,} ({class_distribution[0]/len(df)*100:.2f}%)")
print(f"   Fraudă (1): {class_distribution[1]:,} ({class_distribution[1]/len(df)*100:.2f}%)")
print(f"   Raport: 1:{int(class_distribution[0]/class_distribution[1])}")

# Vizualizare distribuție
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Histogramă
df['Class'].value_counts().plot(kind='bar', ax=axes[0], color=['green', 'red'])
axes[0].set_title('Distribuția Claselor (Dezechilibrul)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Numărul de Tranzacții')
axes[0].set_xlabel('Clasa (0=Non-Fraudă, 1=Fraudă)')
axes[0].set_xticklabels(['Non-Fraudă', 'Fraudă'], rotation=0)

# Pie chart
df['Class'].value_counts().plot(
    kind='pie', autopct='%1.2f%%', ax=axes[1],
    labels=['Non-Fraudă', 'Fraudă'], colors=['green', 'red']
)
axes[1].set_title('Proporția Claselor', fontsize=12, fontweight='bold')
axes[1].set_ylabel('')

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/01_class_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# ETAPA 2: PREPROCESAREA DATELOR
# ============================================================================

print("\n" + "=" * 70)
print("ETAPA 2: PREPROCESAREA DATELOR")
print("=" * 70)

# Separare features și target
X = df.drop('Class', axis=1)
y = df['Class']

print(f"\n📊 Features Shape: {X.shape}")
print(f"📊 Target Shape: {y.shape}")

# Verificare valori lipsă
print(f"\n🔍 Valori Lipsă:")
print(f"   {X.isnull().sum().sum()} valori lipsă în features")
print(f"   {y.isnull().sum()} valori lipsă în target")

# Split date în train/test (ÎNAINTE de SMOTE!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✅ Split Date:")
print(f"   Train: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   Test: {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"   Train - Non-Fraudă: {(y_train==0).sum()}, Fraudă: {(y_train==1).sum()}")
print(f"   Test - Non-Fraudă: {(y_test==0).sum()}, Fraudă: {(y_test==1).sum()}")

# Normalizare cu RobustScaler (mai bun pentru outlieri, valori extreme)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✅ Scalare Date (RobustScaler)")
print(f"   Mean train post-scalare: {X_train_scaled.mean():.4f}")
print(f"   Std train post-scalare: {X_train_scaled.std():.4f}")

# ============================================================================
# APLICARE SMOTE (Synthetic Minority Over-sampling Technique)
# ============================================================================

print("\n" + "=" * 70)
print("APLICARE SMOTE - BALANSARE CLASE")
print("=" * 70)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"\n📊 Post-SMOTE Distribution:")
print(f"   Non-Fraudă: {(y_train_smote==0).sum():,}")
print(f"   Fraudă: {(y_train_smote==1).sum():,}")
print(f"   Raport: 1:1 (Perfect Balanced)")

# Vizualizare efect SMOTE
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

pd.Series(y_train).value_counts().plot(kind='bar', ax=axes[0], color=['green', 'red'])
axes[0].set_title('Distribuție ÎNAINTE de SMOTE (Train)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Numărul de Tranzacții')
axes[0].set_xticklabels(['Non-Fraudă', 'Fraudă'], rotation=0)

pd.Series(y_train_smote).value_counts().plot(kind='bar', ax=axes[1], color=['green', 'red'])
axes[1].set_title('Distribuție DUPĂ SMOTE (Train)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Numărul de Tranzacții')
axes[1].set_xticklabels(['Non-Fraudă', 'Fraudă'], rotation=0)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/02_smote_effect.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# SALVARE ȘI ÎNCĂRCĂRI MODELE
# ============================================================================


def save_models(models_dict, metrics_dict, scaler_obj):
    """Salvează toate modelele + scaler + metrici"""
    joblib.dump(scaler_obj, f'{MODEL_DIR}/scaler.pkl')
    joblib.dump(models_dict, f'{MODEL_DIR}/all_models.pkl')
    joblib.dump(metrics_dict, f'{MODEL_DIR}/metrics.pkl')
    print(f"✅ Modele salvate în {MODEL_DIR}/")

def load_saved_models():
    """Încarcă modelele salvate"""
    if os.path.exists(f'{MODEL_DIR}/all_models.pkl'):
        scaler_loaded = joblib.load(f'{MODEL_DIR}/scaler.pkl')
        models_loaded = joblib.load(f'{MODEL_DIR}/all_models.pkl')
        metrics_loaded = joblib.load(f'{MODEL_DIR}/metrics.pkl')
        print(f"✅ Modele încărcate din {MODEL_DIR}/")
        return scaler_loaded, models_loaded, metrics_loaded
    return None, None, None

# Verifică dacă există modele salvate
scaler_loaded, models_loaded, metrics_loaded = load_saved_models()

# ============================================================================
# ETAPA 3: CONSTRUIREA ȘI ANTRENAREA MODELELOR
# ============================================================================

print("\n" + "=" * 70)
print("ETAPA 3: CONSTRUIREA ȘI ANTRENAREA MODELELOR")
print("=" * 70)

# Dicționar pentru stocarea modelelor
models = {}
predictions = {}
metrics_results = {}

if models_loaded is not None:
    # Folosește modelele salvate
    print("\n🎯 Folosesc MODELE SALVATE (fără reantrenare) ⚡")
    models = models_loaded
    metrics_results = metrics_loaded
    
    # Generează predicții rapid
    for name, model in models.items():
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        predictions[name] = (y_pred, y_proba)
    
    print("✅ Predicții generate instant!")
else:
    print("\n🔄 ANTRENEZ MODELE NOUE...\n")
    
    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 1: LOGISTIC REGRESSION
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n🔹 Model 1: LOGISTIC REGRESSION")
    print("-" * 70)
    
    lr_model = LogisticRegression(
        max_iter=1000, 
        random_state=42, 
        class_weight='balanced'
    )
    
    lr_model.fit(X_train_smote, y_train_smote)
    models['Logistic Regression'] = lr_model
    
    y_pred_lr = lr_model.predict(X_test_scaled)
    y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
    predictions['Logistic Regression'] = (y_pred_lr, y_pred_proba_lr)
    
    print(f"✅ Model antrenat")
    
    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 2: RANDOM FOREST
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n🔹 Model 2: RANDOM FOREST")
    print("-" * 70)
    
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    rf_model.fit(X_train_smote, y_train_smote)
    models['Random Forest'] = rf_model
    
    y_pred_rf = rf_model.predict(X_test_scaled)
    y_pred_proba_rf = rf_model.predict_proba(X_test_scaled)[:, 1]
    predictions['Random Forest'] = (y_pred_rf, y_pred_proba_rf)
    
    print(f"✅ Model antrenat")
    
    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 3: GRADIENT BOOSTING
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n🔹 Model 3: GRADIENT BOOSTING")
    print("-" * 70)
    
    gb_model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        min_samples_split=5,
        random_state=42,
        subsample=0.8
    )
    
    gb_model.fit(X_train_smote, y_train_smote)
    models['Gradient Boosting'] = gb_model
    
    y_pred_gb = gb_model.predict(X_test_scaled)
    y_pred_proba_gb = gb_model.predict_proba(X_test_scaled)[:, 1]
    predictions['Gradient Boosting'] = (y_pred_gb, y_pred_proba_gb)
    
    print(f"✅ Model antrenat")
    
    # ─────────────────────────────────────────────────────────────────────────
    # MODEL 4: XGBOOST
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n🔹 Model 4: XGBOOST")
    print("-" * 70)
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        scale_pos_weight=(y_train_smote==0).sum() / (y_train_smote==1).sum(),
        random_state=42,
        eval_metric='logloss'
    )
    
    xgb_model.fit(X_train_smote, y_train_smote)
    models['XGBoost'] = xgb_model
    
    y_pred_xgb = xgb_model.predict(X_test_scaled)
    y_pred_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
    predictions['XGBoost'] = (y_pred_xgb, y_pred_proba_xgb)
    
    print(f"✅ Model antrenat")

# ============================================================================
# ETAPA 4: EVALUAREA PERFORMANȚEI MODELELOR
# ============================================================================

print("\n" + "=" * 70)
print("ETAPA 4: EVALUAREA PERFORMANȚEI")
print("=" * 70)

# Dacă nu am încărcat din fișier, calculez metricile
if not metrics_loaded:
    for model_name, (y_pred, y_pred_proba) in predictions.items():
        print(f"\n🎯 {model_name.upper()}")
        print("-" * 70)
        
        # Calcul metrici
        accuracy = (y_pred == y_test).mean()
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        
        metrics_results[model_name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'PR-AUC': pr_auc
        }
        
        print(f"✅ Accuracy:   {accuracy:.4f}")
        print(f"✅ Precision:  {precision:.4f} (Proporție predicții pozitive corecte)")
        print(f"✅ Recall:     {recall:.4f} (Proporție fraude detectate)")
        print(f"✅ F1-Score:   {f1:.4f} (Echilibru Precision-Recall)")
        print(f"✅ ROC-AUC:    {roc_auc:.4f} (Performanță generală)")
        print(f"✅ PR-AUC:     {pr_auc:.4f} (Performanță clasa minoritară)")
        
        # Classification report
        print(f"\n📊 Classification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Non-Fraudă', 'Fraudă'], 
                                   zero_division=0))
    
    # Salvează modelele după antrenare
    save_models(models, metrics_results, scaler)
else:
    # Afișează metricile din fișier
    for model_name, metrics in metrics_results.items():
        print(f"\n🎯 {model_name.upper()}")
        print("-" * 70)
        print(f"✅ Accuracy:   {metrics['Accuracy']:.4f}")
        print(f"✅ Precision:  {metrics['Precision']:.4f}")
        print(f"✅ Recall:     {metrics['Recall']:.4f}")
        print(f"✅ F1-Score:   {metrics['F1-Score']:.4f}")
        print(f"✅ ROC-AUC:    {metrics['ROC-AUC']:.4f}")
        print(f"✅ PR-AUC:     {metrics['PR-AUC']:.4f}")

# ============================================================================
# COMPARARE MODELE
# ============================================================================

print("\n" + "=" * 70)
print("COMPARARE MODELE - TABEL SINTETIC")
print("=" * 70)

metrics_df = pd.DataFrame(metrics_results).T
print(f"\n{metrics_df.to_string()}\n")

# Vizualizare comparație
fig, ax = plt.subplots(figsize=(12, 6))
metrics_df.plot(kind='bar', ax=ax)
ax.set_title('Comparație Performanță Modele', fontsize=14, fontweight='bold')
ax.set_ylabel('Scor')
ax.set_xlabel('Model')
ax.legend(loc='lower right', fontsize=9)
ax.set_ylim([0, 1])
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/03_models_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# ROC-AUC CURVES
# ============================================================================

print("\n" + "=" * 70)
print("ANALIZĂ ROC-AUC CURVES")
print("=" * 70)

fig, ax = plt.subplots(figsize=(10, 8))

for model_name, (y_pred, y_pred_proba) in predictions.items():
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    ax.plot(fpr, tpr, label=f'{model_name} (AUC={roc_auc:.4f})', linewidth=2)

ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier (AUC=0.5)', linewidth=1)
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curves - Comparație Modele', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/04_roc_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# PRECISION-RECALL CURVES
# ============================================================================

print("\n" + "=" * 70)
print("ANALIZĂ PRECISION-RECALL CURVES")
print("=" * 70)

fig, ax = plt.subplots(figsize=(10, 8))

for model_name, (y_pred, y_pred_proba) in predictions.items():
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    ax.plot(recall_curve, precision_curve, label=f'{model_name} (PR-AUC={pr_auc:.4f})', linewidth=2)

ax.set_xlabel('Recall', fontsize=11)
ax.set_ylabel('Precision', fontsize=11)
ax.set_title('Precision-Recall Curves - Comparație Modele', fontsize=13, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/05_precision_recall_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# CONFUSION MATRICES
# ============================================================================

print("\n" + "=" * 70)
print("MATRICE DE CONFUZIE")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, (model_name, (y_pred, _)) in enumerate(predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Non-Fraudă', 'Fraudă'],
                yticklabels=['Non-Fraudă', 'Fraudă'])
    axes[idx].set_title(f'{model_name}', fontsize=12, fontweight='bold')
    axes[idx].set_ylabel('Adevărat')
    axes[idx].set_xlabel('Predicție')
    
    # Calculez rate
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    axes[idx].text(0.5, -0.25, f'TPR={tpr:.2%} | FPR={fpr:.2%}',
                   transform=axes[idx].transAxes, ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(f'{IMG_DIR}/06_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# ETAPA 5: INTERPRETABILITATE - FEATURE IMPORTANCE
# ============================================================================

print("\n" + "=" * 70)
print("ETAPA 5: INTERPRETABILITATE - FEATURE IMPORTANCE")
print("=" * 70)

# Random Forest Feature Importance
print("\n🔹 RANDOM FOREST - Feature Importance")
print("-" * 70)

rf_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': models['Random Forest'].feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nTop 10 Features (Random Forest):")
print(rf_importance.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))
top_features = rf_importance.head(15)
ax.barh(range(len(top_features)), top_features['Importance'])
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'])
ax.set_xlabel('Importanță')
ax.set_title('Top 15 Features - Random Forest', fontsize=12, fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/07_feature_importance_rf.png', dpi=300, bbox_inches='tight')
plt.show()

# XGBoost Feature Importance
print("\n🔹 XGBOOST - Feature Importance")
print("-" * 70)

xgb_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': models['XGBoost'].feature_importances_
}).sort_values('Importance', ascending=False)

print(f"\nTop 10 Features (XGBoost):")
print(xgb_importance.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6))
top_features_xgb = xgb_importance.head(15)
ax.barh(range(len(top_features_xgb)), top_features_xgb['Importance'])
ax.set_yticks(range(len(top_features_xgb)))
ax.set_yticklabels(top_features_xgb['Feature'])
ax.set_xlabel('Importanță')
ax.set_title('Top 15 Features - XGBoost', fontsize=12, fontweight='bold')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f'{IMG_DIR}/08_feature_importance_xgb.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# ANALIZA TRANZACȚIILOR CLASIFICATE GREȘIT
# ============================================================================

print("\n" + "=" * 70)
print("ANALIZA TRANZACȚIILOR CLASIFICATE GREȘIT")
print("=" * 70)

best_model_name = max(metrics_results, key=lambda x: metrics_results[x]['F1-Score'])
best_model = models[best_model_name]
y_pred_best, y_pred_proba_best = predictions[best_model_name]

print(f"\n🏆 Cel mai bun model: {best_model_name} (F1-Score={metrics_results[best_model_name]['F1-Score']:.4f})")

# Identificare erori
false_positives = (y_pred_best == 1) & (y_test == 0)
false_negatives = (y_pred_best == 0) & (y_test == 1)

print(f"\n❌ False Positives (Non-fraudă predicționată ca fraudă): {false_positives.sum()}")
print(f"❌ False Negatives (Fraudă predicționată ca non-fraudă): {false_negatives.sum()}")

if false_negatives.sum() > 0:
    print(f"\n⚠️ Analiză False Negatives (Fraudele Ratate):")
    fn_indices = np.where(false_negatives)[0]
    print(f"   Primii 5 FN:")
    for idx in fn_indices[:5]:
        if 'Amount' in X_test.columns:
            print(f"   - Tranzacția {idx}: Predicție={y_pred_proba_best[idx]:.2%}, Amount={X_test.iloc[idx]['Amount']:.2f}")
        else:
            print(f"   - Tranzacția {idx}: Predicție={y_pred_proba_best[idx]:.2%}")

# ============================================================================
# RECOMANDĂRI ȘI CONCLUZII
# ============================================================================

print("\n" + "=" * 70)
print("RECOMANDĂRI ȘI CONCLUZII")
print("=" * 70)

print(f"""
✅ REZULTATE CHEIE:
   • Cel mai bun model: {best_model_name}
   • ROC-AUC: {metrics_results[best_model_name]['ROC-AUC']:.4f} (Excelent!)
   • F1-Score: {metrics_results[best_model_name]['F1-Score']:.4f}
   • Recall: {metrics_results[best_model_name]['Recall']:.4f} ({metrics_results[best_model_name]['Recall']*100:.1f}% fraudelor detectate)

📊 INTERPRETARE METRICILOR:
   • Accuracy: Nu e suficientă pentru date dezechilibrate
   • Precision: % din tranzacții marcate ca fraudă care sunt realmente fraudă
   • Recall: % din fraudele reale care sunt detectate
   • F1-Score: Echilibru între Precision și Recall (IMPORTANT!)
   • ROC-AUC: Performanță pe toate threshold-urile
   • PR-AUC: Performanță specifică clasei minoritare (IMPORTANT!)

🎯 RECOMANDĂRI:
   1. Folosiți {best_model_name} în producție
   2. Setați threshold-ul pe baza necesităților de Precision/Recall
   3. Monitor-ați performanța pe date noi (data drift)
   4. Continuați să colectați date de feedback pentru retrainare
   5. Implementați sistem de alertare pentru False Positives scăzute

🔐 APLICAȚII PRACTICE:
   • Blocare tranzacții suspecte până la verificare
   • Notificare clienți pentru confirmare
   • Analiza tiparelor fraude pentru prevenție
   • Integrare în sistem de risc real-time

💾 MODELE SALVATE:
   • Locație: {MODEL_DIR}/
   • Pentru reset: șterge folderul {MODEL_DIR}/ și rulează din nou

⚡ OPTIMIZARE PENTRU VIITOR:
   • Prima rulare: ~20-30 min antrenare
   • Rulări ulterioare: 3 secunde (încărcare din fișier)
   • Pentru full dataset: comentează sample_size
""")

print("=" * 70)
print("✅ PROIECT FINALIZAT!")
print("=" * 70)
print("\n📁 Grafice generate:")
print("   - 01_class_distribution.png")
print("   - 02_smote_effect.png")
print("   - 03_models_comparison.png")
print("   - 04_roc_curves.png")
print("   - 05_precision_recall_curves.png")
print("   - 06_confusion_matrices.png")
print("   - 07_feature_importance_rf.png")
print("   - 08_feature_importance_xgb.png")
