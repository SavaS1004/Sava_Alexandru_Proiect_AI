Detectarea Fraudelor Financiare prin Inteligență Artificială


Descriere Proiect

Sistem AI complet și profesional pentru detectarea automată a tranzacțiilor frauduloase pe baza unui dataset real de carduri de credit. Proiectul combină **modelele ML avansate** cu o **interfață web interactivă** (Streamlit), permițând analiză în timp real și batch a tranzacțiilor.


Obiectivele Proiectului

-  Explorare și preprocesare dataset cu 284k+ tranzacții
-  Tratare dezechilibru extrem (0.17% fraudă vs 99.83% legitime) cu SMOTE
-  Implementare și comparare 4 algoritmi ML: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
-  Evaluare cu metrici avansate: ROC-AUC, Precision-Recall, F1-Score
-  Salvare și reîncărcare instant a modelelor antrenate
-  Interfață web cu Streamlit + Plotly
-  Analiza predicții individuale și batch (CSV)


Dataset

Sursă: [Credit Card Fraud Detection Dataset - Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Caracteristică | Valoare |
|---|---|
| **Total tranzacții** | 284,807 |
| **Features** | 30 (V1-V28 criptate + Time + Amount) |
| **Tranzacții frauduloase** | 492 (0.17%) |
| **Tranzacții legitime** | 284,315 (99.83%) |
| **Dezechilibru ratio** | 1:578 |


Instalare și Setup

Cerințe Sistem

- **Python:** 3.12+
- **OS:** Windows, macOS, Linux
- **RAM:** 4GB+ (8GB+ pentru antrenare pe dataset complet)
- **Spațiu disk:** 500MB (cu dataset + modele)

Pași de Instalare

1. Clonează sau descarcă proiectul

Dacă e pe GitHub
git clone <link-proiect>
cd Proiect_IA_Sava

SAU descarcă manual și extrago .zip


2. Creează virtual environment cu Python 3.12

Windows (PowerShell):**
powershell
& "C:\Users\[USERNAME]\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv

.\.venv\Scripts\Activate.ps1

3. Upgradează pip și instalează dependențe**

python -m pip install --upgrade pip- nu e obligatoriu
pip install -r requirements.txt


Prima instalare durează 10-15 min
4.Descarcă și plasează dataset

1. Mergi pe [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Descarcă `creditcard.csv`
3. Creează folder `Data/` în rădăcina proiectului
4. Plasează fișierul: `Data/creditcard.csv`


Rulare Proiect

Opțiunea 1: Antrenare Modele + Evaluare

python ProiectIa.py

**Ce se întâmplă:**
1. Încarcă dataset din `Data/creditcard.csv`
2. Explorează și preprocesează date
3. Prima rulare: Antrenează 4 modele (~20-30 min)
4. Rulări ulterioare: Încarcă modele salvate (~3 sec)
5. Evaluează performanță cu metrici avansate
6. Generează 8 grafice PNG în folder `Images`
7. Salvează modele în `Saved_models` pentru reutilizare

Output așteptat:

Dataset Shape: (284807, 31)
SMOTE: (454746, 30)  [Perfect balanced]
Best Model: XGBoost
   ROC-AUC: 0.98+
   F1-Score: 0.87+
Modele salvate în Saved_models/

Opțiunea 2: Interfață Web cu Streamlit

streamlit run app.py

Ce se deschide:
- Browser automat la `http://localhost:8501`
- Tab 1 - Simulare Tranzacție: Introduci suma și test individual
- Tab 2 - Analiză Batch: Încarcă CSV cu tranzacții și analizează în bulk
- Dashboard cu metrici, grafice interactive și predicții real-time

!!Prerequisit: Trebuie să existe `Saved_models/`


Etapele Proiectului Explicite

ETAPA 1: Explorare și Preprocesare Date
- Încărcare CSV de 284k+ tranzacții
- Analiză distribuție clase (dezechilibru evident: 0.17% fraud)
- Detecție și tratare valori lipsă
- Split train/test 80/20 (stratificat)
- Normalizare cu RobustScaler (rezistent la outlieri)

ETAPA 2: Tratare Dezechilibru - SMOTE
- Aplică Synthetic Minority Over-sampling Technique
- Generează sample-uri sintetice pentru clasa minoritară (fraud)
- Rezultat: Dataset perfect balansat 1:1
- De ce SMOTE? Modelele clasice ar ignora fraudele (doar 492 în 284k)

ETAPA 3: Antrenare 4 Modele ML

| Model | Tip | Avantaje | Dezavantaje |
|-------|-----|----------|------------|
| Logistic Regression | Linear | Viteză, interpretabilitate | Capacitate limitată |
| Random Forest | Ensemble | Robust, feature importance | Consum RAM |
| Gradient Boosting | Boosting | Performanță înaltă | Timp antrenare |
| XGBoost | Advanced Boosting | **BEST** - Cea mai bună performanță | Hiperparametri complexi |

Exemplu antrenare:
xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=5, ...)
xgb_model.fit(X_train_smote, y_train_smote)
joblib.dump(xgb_model, 'Saved_models/xgboost_model.pkl')

ETAPA 4: Evaluare Avansată - Metrici Specifice

De ce NU Accuracy?
- Dataset dezechilibrat: Modelul care zice "TOATE sunt legitime" are 99.8% accuracy ❌

Metrici corecte:

| Metrică | Semnificație | Target |
|---------|-------------|--------|
| Precision | % predicții "fraud" care sunt reale | 85%+ |
| Recall | % fraudelor reale detectate | 80%+ |
| F1-Score | Echilibru Precision-Recall | 0.85+ |
| ROC-AUC | Performanță pe toate threshold-urile | 0.98+ |
| PR-AUC | Performanță pe clasa minoritară | 0.90+ |

Rezultate tipice:
XGBoost:
  Accuracy:  0.9980  (nu-l dupa asta!)
  Precision: 0.92    (92% din "fraud" sunt reale)
  Recall:    0.85    (85% din fraudele reale sunt detectate)
  F1-Score:  0.88    (METRIC IMPORTANT!)
  ROC-AUC:   0.98    (EXCELENT!)

ETAPA 5: Interpretabilitate
- Calculează care 15 features au impact maxim
- Random Forest + XGBoost au built-in feature importance
- Ajută la înțelegerea deciziilor modelului

Top 3 features tipice:
1. V3 - Feature criptat (impact mare)
2. V14 - Feature criptat (impact mare)
3. Amount - Suma tranzacție (logic)


Salvare și Reîncărcare Modele

Prima Rulare (Antrenare):
ANTRENEZ MODELELE
TIMP ~20-30 min
Salvate: Saved_models/


Rulări Ulterioare (Instant):

Folosesc MODELE SALVATE (fără reantrenare) 
TIMP ~3 secunde
Predicții generate instant!

Pentru reset complet:

rmdir Saved_models -Recurse -Force  # Windows

python ProiectIa.py                  # Reantrenează


Interfață Streamlit (app.py)

Tab 1: Simulare Tranzacție
- Input: Suma + Moment din zi
- Output: Risc gauge, probabilitate fraudă, recomandare acțiune
- Real-time, instant feedback

Tab 2: Analiză Batch
- Upload CSV cu tranzacții
- Scanare completă în bulk
- Metrici: Total, Suspiciuni, Valoare Risc
- Tabel cu fraudele detectate
- Grafic pie cu distribuție


Biblioteci și Versiuni
pandas==2.3.3              # Manipulare date
numpy==2.4.0               # Calcule numerice
scikit-learn==1.8.0        # ML models + metrici
imbalanced-learn==0.14.1   # SMOTE
xgboost==3.1.2             # Advanced boosting
matplotlib==3.10.8         # Grafice statice
seaborn==0.13.2            # Grafice frumoase
joblib==1.5.3              # Salvare modele
streamlit==1.52.2          # Web interface
plotly==6.5.0              # Grafice interactive


Rezultate Așteptate

Performanță Modele:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9976 | 0.78 | 0.72 | 0.75 | 0.95 |
| Random Forest | 0.9977 | 0.84 | 0.78 | 0.81 | 0.97 |
| Gradient Boosting | 0.9980 | 0.87 | 0.81 | 0.84 | 0.98 |
| **XGBoost** | **0.9983** | **0.91** | **0.85** | **0.88** | **0.985** |

Câștigător: XGBoost - Balanța perfectă între Precision și Recall


Learnings și Concepte Aplicare

### 1. **Imbalanced Classification**
- Cum să lucrez cu date extrem dezechilibrate
- De ce nu folosesc accuracy ca metric principal

### 2. **SMOTE Technique**
- Generare sintetică de sample-uri
- Trade-off între oversampling și informație reală

### 3. **Model Evaluation**
- Metrici specifice pentru imbalanced data
- ROC-AUC vs Precision-Recall

### 4. **Feature Importance**
- Cum determinez care features sunt decisive
- Interpretabilitate AI

### 5. **Model Persistence**
- Salvare și reîncărcare cu joblib
- Production-ready workflows

### 6. **Web Deployment**
- Interfață Streamlit pentru utilizatori non-tehnici
- Real-time predictions


Notă Importantă

- **Features V1-V28 sunt criptate pentru confidențialitate (GDPR compliance)
- Model funcționează pe date istorice, nu real-time
- Necesită reantrenare periodică pe date noi
- **False Positives trebuie minimalizi (user friction)


Referințe și Resurse

Articole Tehnice
1. [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813)
2. [ROC-AUC and Precision-Recall Curves](https://machinelearningmastery.com/roc-curves-and-auc/)
3. [Handling Imbalanced Classification](https://imbalanced-learn.org/)


Documentație
1. [Scikit-learn Documentation](https://scikit-learn.org/)
2. [XGBoost Tutorials](https://xgboost.readthedocs.io/)
3. [Streamlit API Reference](https://docs.streamlit.io/)


Dataset
1. [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)


*Pentru orice întrebări sau sugestii, consultă documentația codului sau mesajele din scriptul principal.*