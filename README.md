# ◆ AXIOM — Automated Intelligence Platform

> **Upload your data. We do the rest.**

Application d'analyse de données zero-friction avec AutoML, explications IA en langage naturel,
et visualisations Power BI-style. L'utilisateur charge un dataset — AXIOM fait tout le reste
automatiquement.

---

## 🚀 Installation & Lancement

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Configurer la clé API Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# 3. Lancer l'application
streamlit run app.py
```

---

## 📋 Fonctionnalités

### ◆ Zéro friction
- **Détection automatique** du type de problème (classification, régression)
- **Paramétrage automatique** de tous les algorithmes
- **Encodage automatique** des variables catégorielles
- **Gestion automatique** des valeurs manquantes

### 📊 Dashboard Power BI-style
- KPIs clés calculés automatiquement
- Distributions, corrélations, relations cible×variables
- Visualisations interactives Plotly

### 🧠 Machine Learning automatique
| Type | Algorithmes |
|------|-------------|
| Classification | Random Forest, Gradient Boosting, Extra Trees, Logistic Regression, KNN |
| Régression | Random Forest, Gradient Boosting, Extra Trees, Ridge, ElasticNet, KNN |
| Clustering | K-Means (auto-K), Gaussian Mixture, Agglomerative |

- Cross-validation 5-fold automatique
- Feature importance
- Matrice de confusion, courbe ROC, résidus

### 🔍 Analyse approfondie
- Clustering 2D/3D avec projection PCA
- Radar plots par segment
- Scatter matrix, analyse bivariée
- Détection outliers IQR + heatmap mensuels

### 🎯 Prédiction individuelle
- Interface formulaire auto-générée depuis les colonnes
- Prédiction en temps réel + score de confiance
- Explication IA de chaque prédiction

### 📦 Scoring en batch
- Upload d'un nouveau fichier sans variable cible
- Application du meilleur modèle sur toutes les lignes
- Export CSV/Excel avec scores + intervalles de confiance

### 📅 Analyse temporelle
- Décomposition saisonnière (tendance + saisonnalité + résidus)
- Détection d'anomalies temporelles (Z-score)
- Prévisions ML (Gradient Boosting + intervalles de confiance)

### 🔎 Monitoring & Dérive
- Comparaison distributions référence vs nouveau dataset
- PSI (Population Stability Index)
- Test de Kolmogorov-Smirnov
- Alertes automatiques avec explication IA

### 💬 IA Explicative (Claude)
- Rapport collectif en langage naturel
- Explication individuelle de chaque variable importante
- Chat conversationnel sur vos données
- Explications de chaque prédiction

### 📄 Rapport complet
- Export Excel multi-onglets
- Export CSV des données scorées
- Rapport narratif téléchargeable

---

## 🗂 Datasets de démonstration inclus

| Dataset | Lignes | Description |
|---------|--------|-------------|
| 💼 Ventes & Commercial | 800 | Prédiction churn client |
| 👥 Ressources Humaines | 600 | Prédiction attrition employé |
| 🏦 Risque Financier | 500 | Prédiction défaut de paiement |
| 👤 Clients & SaaS | 1000 | Segmentation + prédiction churn |

---

## 🏗 Architecture

```
axiom/
├── app.py              # Application principale Streamlit (1800+ lignes)
├── ml_engine.py        # Moteur AutoML (détection, entraînement, évaluation)
├── demo_data.py        # Générateur de datasets de démonstration
├── extra_pages.py      # Pages supplémentaires (prédiction, batch, temporel, monitoring)
├── requirements.txt    # Dépendances Python
├── .streamlit/
│   └── config.toml    # Configuration Streamlit
└── README.md           # Cette documentation
```

---

## 🎨 Stack technique

| Composant | Technologie |
|-----------|-------------|
| UI        | Streamlit 1.32+ |
| Design    | CSS custom (Playfair Display + DM Sans + JetBrains Mono) |
| ML        | scikit-learn 1.3+ |
| Viz       | Plotly 5.18+ |
| Stats     | scipy + statsmodels |
| IA        | Anthropic Claude Sonnet |
| Données   | pandas + numpy |

---

## 📌 Formats supportés

- **CSV** (.csv)
- **Excel** (.xlsx, .xls)
- **JSON** (.json)
- **Parquet** (.parquet) — via modification de `load_file()`

---

## ⚠ Notes importantes

- La clé API Anthropic est requise pour les explications IA et le chat
- Sans clé API, les fonctionnalités ML/visualisation restent 100% fonctionnelles
- Taille maximale d'upload : 500 MB (configurable dans `.streamlit/config.toml`)
- Pour les datasets > 100k lignes, le scoring batch peut prendre quelques minutes
