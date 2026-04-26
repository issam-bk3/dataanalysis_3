"""
AXIOM — Demo Dataset Generator
Generates realistic enterprise datasets for testing
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def generate_sales_dataset(n=800, seed=42):
    """Retail/Sales dataset — ideal for classification + regression"""
    np.random.seed(seed)
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    regions = ["Nord", "Sud", "Est", "Ouest", "Centre"]
    categories = ["Électronique", "Vêtements", "Alimentation", "Maison", "Sport"]
    channels = ["En ligne", "Magasin", "B2B", "Téléphone"]
    segments = ["PME", "Grand Compte", "Particulier", "Administration"]

    region = np.random.choice(regions, n)
    category = np.random.choice(categories, n)
    channel = np.random.choice(channels, n, p=[0.45, 0.30, 0.15, 0.10])
    segment = np.random.choice(segments, n, p=[0.35, 0.25, 0.30, 0.10])

    base_revenue = {
        "Électronique": 1200, "Vêtements": 300, "Alimentation": 150,
        "Maison": 450, "Sport": 380
    }
    channel_mult = {"En ligne": 1.2, "Magasin": 1.0, "B2B": 1.8, "Téléphone": 0.9}
    region_mult  = {"Nord": 1.1, "Sud": 0.95, "Est": 1.05, "Ouest": 1.0, "Centre": 1.15}

    revenue = np.array([
        base_revenue[cat] * channel_mult[ch] * region_mult[reg] *
        np.random.lognormal(0, 0.35)
        for cat, ch, reg in zip(category, channel, region)
    ])

    units     = np.maximum(1, (revenue / np.random.uniform(50, 400, n)).astype(int))
    margin    = revenue * np.random.uniform(0.08, 0.45, n)
    discount  = np.random.choice([0, 5, 10, 15, 20, 25], n, p=[0.40, 0.20, 0.20, 0.10, 0.06, 0.04])
    days_del  = np.random.choice([1, 2, 3, 5, 7, 14], n, p=[0.10, 0.25, 0.30, 0.20, 0.10, 0.05])
    rating    = np.clip(np.random.normal(3.8, 0.7, n), 1, 5).round(1)
    returned  = (revenue < 200) & (np.random.rand(n) < 0.08) | (discount > 15) & (np.random.rand(n) < 0.05)
    churn     = (rating < 3.0) | (returned) | (days_del > 7) & (np.random.rand(n) < 0.3)

    df = pd.DataFrame({
        "Date": dates,
        "Région": region,
        "Catégorie": category,
        "Canal": channel,
        "Segment": segment,
        "Chiffre d'affaires (€)": revenue.round(2),
        "Unités vendues": units,
        "Marge brute (€)": margin.round(2),
        "Remise (%)": discount,
        "Délai livraison (j)": days_del,
        "Note client": rating,
        "Retour produit": returned.astype(int),
        "Risque churn": churn.astype(int),
    })
    return df


def generate_hr_dataset(n=600, seed=99):
    """HR / People Analytics dataset"""
    np.random.seed(seed)
    depts = ["Ingénierie", "Marketing", "Finance", "RH", "Ventes", "Opérations"]
    levels = ["Junior", "Confirmé", "Senior", "Manager", "Directeur"]
    contracts = ["CDI", "CDD", "Freelance"]
    gender = ["Homme", "Femme"]

    dept  = np.random.choice(depts, n)
    level = np.random.choice(levels, n, p=[0.25, 0.30, 0.25, 0.15, 0.05])
    ctrt  = np.random.choice(contracts, n, p=[0.70, 0.20, 0.10])
    gen   = np.random.choice(gender, n)

    base_sal = {"Junior": 32000, "Confirmé": 45000, "Senior": 62000, "Manager": 80000, "Directeur": 110000}
    dept_mult = {"Ingénierie": 1.25, "Marketing": 1.0, "Finance": 1.15, "RH": 0.90, "Ventes": 1.05, "Opérations": 0.95}

    salary = np.array([
        base_sal[lv] * dept_mult[dp] * np.random.uniform(0.85, 1.15)
        for lv, dp in zip(level, dept)
    ])
    # Gender pay gap (realistic, sadly)
    salary = np.where(np.array(gen) == "Femme", salary * np.random.uniform(0.88, 0.98, n), salary)

    experience = np.clip(np.random.normal(5, 4, n), 0, 35).astype(int)
    perf_score = np.clip(np.random.normal(3.4, 0.8, n), 1, 5).round(1)
    absences   = np.maximum(0, np.random.poisson(3, n))
    training_h = np.random.choice([0, 8, 16, 24, 40, 80], n, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
    tenure     = np.clip(np.random.exponential(3.5, n), 0.1, 25).round(1)
    satisfaction = np.clip(np.random.normal(3.5, 1.0, n), 1, 5).round(1)
    overtime   = np.maximum(0, np.random.normal(4, 6, n).round(1))

    attrition = (
        (satisfaction < 2.5) |
        ((perf_score < 2.0) & (np.random.rand(n) < 0.6)) |
        ((absences > 10) & (np.random.rand(n) < 0.4)) |
        (np.random.rand(n) < 0.08)
    )

    df = pd.DataFrame({
        "Département": dept,
        "Niveau": level,
        "Contrat": ctrt,
        "Genre": gen,
        "Salaire annuel (€)": salary.round(0),
        "Expérience (ans)": experience,
        "Ancienneté (ans)": tenure,
        "Score performance": perf_score,
        "Jours d'absence": absences,
        "Heures formation": training_h,
        "Heures supplémentaires/sem": overtime,
        "Satisfaction": satisfaction,
        "Attrition": attrition.astype(int),
    })
    return df


def generate_financial_dataset(n=500, seed=77):
    """Financial / Credit Risk dataset"""
    np.random.seed(seed)
    industries = ["Tech", "Retail", "Manufacturing", "Services", "Healthcare", "Construction"]
    sizes = ["TPE (<10)", "PME (10-250)", "ETI (250-5000)", "GE (>5000)"]
    ratings = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]

    industry = np.random.choice(industries, n)
    size     = np.random.choice(sizes, n, p=[0.30, 0.40, 0.20, 0.10])
    rating   = np.random.choice(ratings, n, p=[0.05, 0.10, 0.20, 0.25, 0.20, 0.12, 0.08])

    revenue  = np.random.lognormal(12, 2, n)
    ebitda   = revenue * np.random.uniform(-0.05, 0.35, n)
    net_inc  = ebitda * np.random.uniform(0.3, 0.85, n)
    total_assets = revenue * np.random.uniform(0.5, 3.0, n)
    debt     = total_assets * np.random.uniform(0.1, 0.8, n)
    equity   = total_assets - debt
    cash     = total_assets * np.random.uniform(0.02, 0.25, n)
    employees = np.maximum(1, (revenue / np.random.uniform(80000, 200000, n)).astype(int))
    leverage = debt / (equity + 1)
    current_ratio = (cash * 2) / (debt * 0.3 + 1)
    roe      = np.clip(net_inc / (equity + 1) * 100, -50, 80)

    default_prob = (
        0.03 +
        (leverage > 3) * 0.15 +
        (current_ratio < 1) * 0.12 +
        (ebitda < 0) * 0.25 +
        np.where(np.array(rating).reshape(-1) == "CCC", 0.30, 0) +
        np.where(np.array(rating).reshape(-1) == "B",  0.15, 0)
    )
    default = np.random.rand(n) < np.clip(default_prob, 0, 1)

    df = pd.DataFrame({
        "Industrie": industry,
        "Taille": size,
        "Rating crédit": rating,
        "Chiffre d'affaires (k€)": (revenue / 1000).round(1),
        "EBITDA (k€)": (ebitda / 1000).round(1),
        "Résultat net (k€)": (net_inc / 1000).round(1),
        "Total actif (k€)": (total_assets / 1000).round(1),
        "Dette totale (k€)": (debt / 1000).round(1),
        "Trésorerie (k€)": (cash / 1000).round(1),
        "Effectif": employees,
        "Levier financier": leverage.round(2),
        "Current ratio": current_ratio.round(2),
        "ROE (%)": roe.round(1),
        "Défaut de paiement": default.astype(int),
    })
    return df


def generate_customer_dataset(n=1000, seed=55):
    """Customer segmentation + churn dataset"""
    np.random.seed(seed)
    countries = ["France", "Belgique", "Suisse", "Canada", "Maroc", "Sénégal"]
    plans = ["Gratuit", "Starter", "Pro", "Enterprise"]
    acq   = ["Organique", "Publicité", "Référence", "Événement", "Partenaire"]

    country = np.random.choice(countries, n, p=[0.45, 0.15, 0.10, 0.12, 0.10, 0.08])
    plan    = np.random.choice(plans, n, p=[0.30, 0.30, 0.28, 0.12])
    channel = np.random.choice(acq, n, p=[0.35, 0.28, 0.18, 0.10, 0.09])

    price_map = {"Gratuit": 0, "Starter": 29, "Pro": 99, "Enterprise": 499}
    mrr = np.array([price_map[p] * np.random.uniform(0.9, 1.3) for p in plan])

    age_acct   = np.maximum(0.1, np.random.exponential(18, n)).round(1)  # months
    logins_pw  = np.maximum(0, np.random.poisson(4, n))
    features   = np.clip(np.random.poisson(6, n), 0, 20)
    support_t  = np.maximum(0, np.random.poisson(1.5, n))
    nps        = np.clip(np.random.normal(30, 40, n), -100, 100).round(0)
    sessions   = np.maximum(0, np.random.normal(12, 8, n)).round(0)
    last_login = np.maximum(0, np.random.exponential(7, n)).round(0)  # days ago

    clv = mrr * age_acct * np.random.uniform(0.8, 1.2, n)
    segment = pd.cut(clv, bins=[-1, 50, 500, 5000, 1e9],
                     labels=["Dormant", "Actif", "Premium", "VIP"])

    churn = (
        (logins_pw < 1) |
        (last_login > 30) |
        ((nps < -20) & (np.random.rand(n) < 0.5)) |
        ((plan == "Gratuit") & (age_acct > 12) & (np.random.rand(n) < 0.4)) |
        (np.random.rand(n) < 0.05)
    )

    df = pd.DataFrame({
        "Pays": country,
        "Abonnement": plan,
        "Canal acquisition": channel,
        "MRR (€)": mrr.round(2),
        "Ancienneté compte (mois)": age_acct,
        "Connexions/semaine": logins_pw,
        "Fonctionnalités utilisées": features,
        "Tickets support": support_t,
        "NPS": nps.astype(int),
        "Sessions/mois": sessions.astype(int),
        "Dernière connexion (j)": last_login.astype(int),
        "CLV estimé (€)": clv.round(2),
        "Segment": segment.astype(str),
        "Churn": churn.astype(int),
    })
    return df


DEMO_DATASETS = {
    "💼 Ventes & Commercial": {
        "desc": "800 transactions — Régions, catégories, marges, satisfaction client, prédiction churn",
        "fn": generate_sales_dataset,
        "target_hint": "Risque churn",
    },
    "👥 Ressources Humaines": {
        "desc": "600 employés — Salaires, performances, satisfaction, prédiction attrition",
        "fn": generate_hr_dataset,
        "target_hint": "Attrition",
    },
    "🏦 Risque Financier": {
        "desc": "500 entreprises — Ratios financiers, ratings, prédiction défaut de paiement",
        "fn": generate_financial_dataset,
        "target_hint": "Défaut de paiement",
    },
    "👤 Clients & SaaS": {
        "desc": "1000 clients — Comportement, MRR, NPS, segmentation, prédiction churn",
        "fn": generate_customer_dataset,
        "target_hint": "Churn",
    },
}
