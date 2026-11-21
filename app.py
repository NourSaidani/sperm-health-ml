import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from matplotlib.patches import Circle, Wedge
from xgboost import XGBClassifier

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Sperm Health ML - Prédiction Clinique",
    page_icon="🔬",
    layout="wide",
)

EMERAUDE, AMBRE, CORAIL = "#10B981", "#F59E0B", "#EF4444"
BLEU, MARINE, TRACK, GRIS = "#1E56A0", "#0F2942", "#E3EAF3", "#6B7A90"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Plus Jakarta Sans", "Segoe UI", "Helvetica", "DejaVu Sans"],
    "text.color": MARINE,
    "axes.labelcolor": GRIS,
    "xtick.color": GRIS,
    "ytick.color": MARINE,
})

METRIQUES = {
    "n": 100, "normaux": 88, "alteres": 12,
    "auc": "0.687", "auc_std": "± 0.091",
    "acc": "85.0 %", "acc_detail": "17 / 20 bien classés",
    "recall": "50.0 %",
}

NOMS_FR = {
    "Season": "Saison",
    "Age": "Âge",
    "Childish_diseases": "Maladies infantiles",
    "Accident_trauma": "Accident / traumatisme",
    "Surgical_intervention": "Intervention chirurgicale",
    "High_fevers": "Fièvres élevées",
    "Alcohol_consumption": "Alcool",
    "Smoking_habit": "Tabagisme",
    "Sitting_hours": "Activité quotidienne",
}

SAISONS = {"Hiver (-1)": -1.0, "Printemps (-0.33)": -0.33, "Été (0.33)": 0.33, "Automne (1)": 1.0}
TABAC = {"Non-fumeur": -1, "Occasionnel": 0, "Quotidien": 1}
ALCOOL = {
    "Jamais / Rarement (1.0)": 1.0,
    "Une fois par semaine (0.8)": 0.8,
    "Plusieurs fois par semaine (0.6)": 0.6,
    "Tous les jours (0.4)": 0.4,
    "Plusieurs fois par jour (0.2)": 0.2,
}
FIEVRE = {"Aucune (> 1 an)": 1, "Il y a plus de 3 mois": 0, "Il y a moins de 3 mois": -1}

# Niveau d'activité -> (valeur envoyée au modèle, texte court)
ACTIVITE = {
    "Actif / Sportif (moins de 4h assis/jour)": (0.20, "moins de 4 h"),
    "Modéré / Travail de bureau avec pauses (~7h assis/jour)": (0.45, "environ 7 h"),
    "Sédentaire / Assis toute la journée (>11h assis/jour)": (0.75, "plus de 11 h"),
}
ACT_LOW, ACT_MID, ACT_HIGH = list(ACTIVITE)

# Seuils de référence OMS (6e édition, 2021) pour le spermogramme de confirmation
SEUILS_OMS = [
    ("Mobilité totale", "≥ 42 %"),
    ("Mobilité progressive", "≥ 30 %"),
    ("Concentration", "≥ 16 millions/mL"),
]

# ----------------------------------------------------------------------------
# PROFILS PRÉ-REMPLIS
# ----------------------------------------------------------------------------
PRESET_FAIBLE = {
    "age": 28, "saison": "Hiver (-1)", "tabac": "Non-fumeur",
    "alcool": "Jamais / Rarement (1.0)", "activite": ACT_LOW,
    "fievre": "Aucune (> 1 an)", "maladies": "Non", "trauma": "Non", "chir": "Non",
}
PRESET_ELEVE = {
    "age": 33, "saison": "Automne (1)", "tabac": "Quotidien",
    "alcool": "Plusieurs fois par semaine (0.6)", "activite": ACT_HIGH,
    "fievre": "Il y a plus de 3 mois", "maladies": "Oui", "trauma": "Oui", "chir": "Oui",
}


def charger_preset(preset: dict):
    """Callback des boutons : écrit les valeurs dans les widgets AVANT leur rendu."""
    for cle, valeur in preset.items():
        st.session_state[f"w_{cle}"] = valeur


for cle, valeur in PRESET_FAIBLE.items():
    st.session_state.setdefault(f"w_{cle}", valeur)

# ----------------------------------------------------------------------------
# CSS PERSONNALISÉ
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, .stMarkdown p, label, input, button,
[data-testid="stWidgetLabel"] p, [data-testid="stDataFrame"], div[data-baseweb="select"] * {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.stApp { background: linear-gradient(160deg, #F4F7FB 0%, #EEF4FA 100%); color: #0F2942; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }

@keyframes fadeInUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
@keyframes pulseDot {
    0%   { box-shadow: 0 0 0 0 var(--c-soft); }
    70%  { box-shadow: 0 0 0 9px rgba(0,0,0,0); }
    100% { box-shadow: 0 0 0 0 rgba(0,0,0,0); }
}
@keyframes pulseRisk {
    0%   { box-shadow: 0 0 0 0 rgba(239,68,68,0.40); }
    70%  { box-shadow: 0 0 0 16px rgba(239,68,68,0); }
    100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
}

.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #0F2942 0%, #1E56A0 100%);
    border-radius: 20px; padding: 30px 36px; margin-bottom: 18px;
    box-shadow: 0 12px 32px rgba(15, 41, 66, 0.25); animation: fadeInUp .7s ease both;
}
.hero::before {
    content: ""; position: absolute; right: -60px; top: -80px; width: 320px; height: 320px;
    border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,0.16), rgba(255,255,255,0) 70%);
}
.hero::after {
    content: ""; position: absolute; right: 140px; bottom: -120px; width: 260px; height: 260px;
    border-radius: 50%; background: radial-gradient(circle, rgba(16,185,129,0.22), rgba(16,185,129,0) 70%);
}
.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 2.1rem;
    line-height: 1.2; color: #FFFFFF; margin: 14px 0 8px 0; position: relative; z-index: 1;
}
.hero-sub { color: rgba(255,255,255,0.82); font-size: 1.02rem; max-width: 820px; position: relative; z-index: 1; }
.chips { margin-top: 16px; position: relative; z-index: 1; }
.chip {
    display: inline-block; margin: 0 8px 6px 0; padding: 5px 13px; border-radius: 999px;
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25);
    color: #fff; font-size: .78rem; font-weight: 500;
}

.badge {
    --c: #10B981; --c-soft: rgba(16,185,129,0.55);
    display: inline-flex; align-items: center; gap: 9px; padding: 6px 14px; border-radius: 999px;
    font-size: .70rem; font-weight: 700; letter-spacing: .09em; position: relative; z-index: 1;
    background: rgba(16,185,129,0.14); color: #6EE7B7; border: 1px solid rgba(110,231,183,0.45);
}
.badge .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--c); animation: pulseDot 1.8s infinite; }
.badge.light { color: #0F2942; background: #FFFFFF; border: 1px solid #DCE6F2; }
.badge.warn { --c: #F59E0B; --c-soft: rgba(245,158,11,0.55); }
.badge.risk { --c: #EF4444; --c-soft: rgba(239,68,68,0.55); }
.badge.here { letter-spacing: .03em; font-size: .85rem; text-transform: none; }

div[class*="st-key-card"] {
    background: rgba(255,255,255,0.78);
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(15,41,66,0.07); border-radius: 16px; padding: 22px 24px;
    box-shadow: 0 8px 24px rgba(15, 41, 66, 0.08); animation: fadeInUp .6s ease both;
}
.section-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 1.12rem; color: #0F2942; margin: 0 0 4px 0; }
.section-sub { color: #6B7A90; font-size: .86rem; margin-bottom: 12px; }

.result {
    --c: #10B981; --c-soft: rgba(16,185,129,0.55);
    border-radius: 16px; padding: 18px 20px; margin: 4px 0 10px 0; border: 1px solid #A7F3D0;
    background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%); animation: fadeInUp .6s ease both;
}
.result.warn { --c: #F59E0B; --c-soft: rgba(245,158,11,0.55); border-color: #FCD34D; background: linear-gradient(135deg, #FFFBEB 0%, #FFFFFF 100%); }
.result.risk { --c: #EF4444; --c-soft: rgba(239,68,68,0.55); border-color: #FCA5A5;
    background: linear-gradient(135deg, #FEF2F2 0%, #FFFFFF 100%);
    animation: fadeInUp .6s ease both, pulseRisk 2s ease-out .6s infinite; }
.result-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.22rem; color: var(--c); margin: 12px 0 4px 0; }
.result-text { color: #31445C; font-size: .92rem; }
.result-text b { color: #0F2942; }

/* ---------- Encadré clinique ---------- */
.clinic { background: #F7FAFF; border: 1px solid #DCE6F2; border-radius: 14px; padding: 14px 16px; margin-top: 10px; animation: fadeInUp .6s ease both; }
.clinic-title { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: .98rem; color: #0F2942; margin-bottom: 8px; }
.cmp { width: 100%; border-collapse: collapse; font-size: .83rem; }
.cmp th { text-align: left; color: #6B7A90; font-weight: 600; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; padding: 4px 6px; border-bottom: 1px solid #DCE6F2; }
.cmp td { padding: 6px; border-bottom: 1px solid #EDF2F8; color: #31445C; }
.cmp td:first-child { color: #0F2942; font-weight: 500; }
.cmp .me { color: #1E56A0; font-weight: 700; }
.who { margin-top: 12px; font-size: .83rem; color: #31445C; }
.who-pill { display: inline-block; margin: 6px 6px 0 0; padding: 4px 11px; border-radius: 999px; background: #E8F0FB; color: #1E56A0; font-weight: 600; font-size: .78rem; }
.note { margin-top: 10px; padding: 9px 12px; border-left: 4px solid #F59E0B; background: #FFFBEB; border-radius: 8px; color: #5B4A12; font-size: .8rem; }

/* ---------- Analyse automatique ---------- */
.analysis { margin-top: 12px; padding: 14px 16px; border-radius: 14px; background: #F7FAFF; border: 1px solid #DCE6F2; color: #1B2B3F; font-size: .9rem; animation: fadeInUp .6s ease both; }
.analysis div { margin: 4px 0; }

.kpi {
    background: rgba(255,255,255,0.85); border: 1px solid rgba(15,41,66,0.07); border-left: 5px solid #1E56A0;
    border-radius: 16px; padding: 16px 18px; box-shadow: 0 8px 24px rgba(15, 41, 66, 0.08);
    transition: transform .25s ease, box-shadow .25s ease; animation: fadeInUp .6s ease both;
}
.kpi:hover { transform: translateY(-3px); box-shadow: 0 14px 30px rgba(15, 41, 66, 0.14); }
.kpi.green { border-left-color: #10B981; } .kpi.amber { border-left-color: #F59E0B; } .kpi.red { border-left-color: #EF4444; }
.kpi-label { color: #6B7A90; font-size: .76rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.kpi-value { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 1.95rem; color: #0F2942; font-variant-numeric: tabular-nums; margin: 4px 0 2px 0; }
.kpi-sub { color: #6B7A90; font-size: .8rem; }

.st-key-btn_low button, .st-key-btn_high button {
    border-radius: 14px; font-weight: 600; padding: 0.65rem 1rem; background: #FFFFFF;
    transition: transform .22s ease, box-shadow .22s ease, background .22s ease, color .22s ease;
    box-shadow: 0 4px 14px rgba(15, 41, 66, 0.07);
}
.st-key-btn_low button { border: 1.5px solid #10B981; color: #0B7A57; }
.st-key-btn_high button { border: 1.5px solid #EF4444; color: #B42323; }
.st-key-btn_low button:hover { transform: translateY(-3px); background: #10B981; color: #FFFFFF; border-color: #10B981; box-shadow: 0 10px 22px rgba(16,185,129,0.35); }
.st-key-btn_high button:hover { transform: translateY(-3px); background: #EF4444; color: #FFFFFF; border-color: #EF4444; box-shadow: 0 10px 22px rgba(239,68,68,0.35); }
.st-key-btn_low button:hover p, .st-key-btn_high button:hover p { color: #FFFFFF; }

button[data-baseweb="tab"] { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 600; font-size: 1rem; }
button[data-baseweb="tab"][aria-selected="true"] { color: #1E56A0; }
div[data-baseweb="tab-highlight"] { background-color: #1E56A0; height: 3px; border-radius: 3px; }

div[data-baseweb="select"] > div { border-radius: 12px; }
[data-testid="stWidgetLabel"] p { font-weight: 500; color: #31445C; }
div[role="slider"] { background-color: #1E56A0 !important; }
[data-testid="stExpander"] { border-radius: 14px; background: rgba(255,255,255,0.7); }
[data-testid="stImage"] img, [data-testid="stImageContainer"] img { animation: fadeInUp .6s ease both; }
[data-testid="StyledFullScreenButton"] { display: none; }

.disclaimer { color: #6B7A90; font-size: .78rem; margin-top: 8px; }
.legend { color: #6B7A90; font-size: .82rem; margin-bottom: 4px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def h(html: str) -> str:
    """Nettoie l'indentation pour que Streamlit n'interprète pas le HTML comme du code."""
    return "\n".join(ligne.strip() for ligne in html.splitlines() if ligne.strip())


# ----------------------------------------------------------------------------
# MODÈLE (logique inchangée)
# ----------------------------------------------------------------------------
@st.cache_resource
def charger_modele_et_donnees():
    df = pd.read_csv("data/processed/cleaned_dataset.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=88 / 12,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X, y)
    os.makedirs("models", exist_ok=True)
    model.save_model("models/xgboost_sperm_health.json")
    return df, model


df, model = charger_modele_et_donnees()
COLONNES = list(df.drop(columns=["target"]).columns)

# Scores de risque de toute la cohorte (pour la courbe de positionnement)
scores_cohorte = model.predict_proba(df[COLONNES])[:, 1]
scores_normaux = scores_cohorte[df["target"].values == 0]
scores_alteres = scores_cohorte[df["target"].values == 1]


# ----------------------------------------------------------------------------
# DÉCODAGE LISIBLE DE LA COHORTE (aucune valeur normalisée affichée)
# ----------------------------------------------------------------------------
def indicateurs(sub: pd.DataFrame) -> dict:
    age = 18 + sub["Age"] * 18
    return {
        "Âge moyen": f"{age.mean():.1f} ans",
        "Fumeurs (même occasionnels)": f"{(sub['Smoking_habit'] >= 0).mean():.0%}",
        "Temps assis par jour": f"{(sub['Sitting_hours'] * 16).mean():.1f} h",
        "Alcool plusieurs fois par semaine ou plus": f"{(sub['Alcohol_consumption'] <= 0.6 + 1e-9).mean():.0%}",
        "Fièvre élevée dans l'année": f"{(sub['High_fevers'] < 1).mean():.0%}",
    }


IND_NORMAL = indicateurs(df[df["target"] == 0])
IND_ALTERE = indicateurs(df[df["target"] == 1])


def plus_proche(valeur: float, mapping: dict) -> str:
    return min(mapping, key=lambda k: abs(mapping[k] - valeur))


def decoder_cohorte(data: pd.DataFrame) -> pd.DataFrame:
    """Version lisible du fichier : années, libellés, heures, Oui/Non."""
    inv_tabac = {v: k for k, v in TABAC.items()}
    inv_fievre = {v: k for k, v in FIEVRE.items()}
    return pd.DataFrame({
        "Saison": data["Season"].map(lambda v: plus_proche(v, SAISONS).split(" (")[0]),
        "Âge (ans)": (18 + data["Age"] * 18).round().astype(int),
        "Tabagisme": data["Smoking_habit"].map(inv_tabac),
        "Alcool": data["Alcohol_consumption"].map(lambda v: plus_proche(v, ALCOOL).split(" (")[0]),
        "Heures assis / jour": (data["Sitting_hours"] * 16).round(1),
        "Fièvre élevée": data["High_fevers"].map(inv_fievre),
        "Diagnostic": np.where(data["target"] == 1, "Altéré", "Normal"),
    })


# ----------------------------------------------------------------------------
# OUTILS GRAPHIQUES (matplotlib -> PNG transparent -> st.image)
# ----------------------------------------------------------------------------
def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = min(max(t, 0.0), 1.0)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(x + (y - x) * t):02X}" for x, y in zip(a, b))


def couleur_risque(p: float) -> str:
    if p <= 0.40:
        return lerp_hex(EMERAUDE, AMBRE, p / 0.40)
    return lerp_hex(AMBRE, CORAIL, (p - 0.40) / 0.35)


def figure_transparente(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    for cote in ("top", "right", "left", "bottom"):
        ax.spines[cote].set_visible(False)
    return fig, ax


def afficher(fig):
    """Affichage propre : PNG transparent en mémoire, aucun avertissement Streamlit."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    st.image(buf, width="stretch")


def dessiner_jauge(proba: float, couleur_texte: str):
    fig, ax = figure_transparente((5, 3.1))
    N = 90
    for i in range(N):
        t0 = i / N
        th_haut = 180 - t0 * 180
        th_bas = 180 - (t0 + 1 / N) * 180 - 0.6
        couleur = couleur_risque(t0) if t0 < proba else TRACK
        ax.add_patch(Wedge((0, 0), 1.0, th_bas, th_haut, width=0.26, facecolor=couleur, edgecolor="none"))
    ang = np.pi * (1 - proba)
    r = 0.87
    ax.add_patch(Circle((r * np.cos(ang), r * np.sin(ang)), 0.085, facecolor="white",
                        edgecolor=couleur_risque(proba), linewidth=3, zorder=5))
    ax.text(0, 0.18, f"{proba:.1%}", ha="center", va="center", fontsize=30, fontweight="bold", color=couleur_texte)
    ax.text(0, -0.10, "Probabilité d'altération", ha="center", va="center", fontsize=10, color=GRIS)
    ax.text(-0.87, -0.17, "0 %", ha="center", fontsize=9, color=GRIS)
    ax.text(0.87, -0.17, "100 %", ha="center", fontsize=9, color=GRIS)
    ax.text(0, 1.10, "50 %", ha="center", fontsize=8, color=GRIS)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.30, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def barres_arrondies(serie: pd.Series, couleurs, fmt=None, signe: bool = False):
    """Barres horizontales aux extrémités arrondies. fmt=None : pas de chiffres."""
    n = len(serie)
    fig, ax = figure_transparente((6.2, 0.46 * n + 0.8))
    vmax = max(float(serie.abs().max()), 1e-9)
    lw = 11
    for y, (v, c) in enumerate(zip(serie.values, couleurs)):
        if not signe:
            ax.plot([0, vmax], [y, y], lw=lw, color=TRACK, solid_capstyle="round", zorder=1)
        ax.plot([0, v], [y, y], lw=lw, color=c, solid_capstyle="round", zorder=2)
        if fmt:
            ax.text(vmax * 1.07, y, fmt.format(v), va="center", ha="left", fontsize=9,
                    fontweight="bold", color=MARINE)
    ax.set_yticks(range(n))
    ax.set_yticklabels(serie.index, fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    if signe:
        ax.axvline(0, color=GRIS, lw=0.8, alpha=0.5, zorder=0)
        ax.set_xlim(-vmax * 1.15, vmax * 1.15)
    else:
        ax.set_xlim(-vmax * 0.03, vmax * 1.32)
    ax.set_ylim(-0.7, n - 0.3)
    fig.tight_layout()
    return fig


def courbe_positionnement(proba: float, couleur: str):
    """Distribution des scores de risque de la cohorte + marqueur du patient."""
    x = np.linspace(0, 1, 300)

    def densite(vals, bw=0.05):
        z = (x[:, None] - np.asarray(vals)[None, :]) / bw
        return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(vals) * bw * np.sqrt(2 * np.pi))

    d_norm, d_alt = densite(scores_normaux), densite(scores_alteres)
    fig, ax = figure_transparente((6.2, 3.1))
    ax.fill_between(x, d_norm, color=EMERAUDE, alpha=0.30)
    ax.plot(x, d_norm, color=EMERAUDE, lw=2.2, label=f"Patients normaux ({len(scores_normaux)})")
    ax.fill_between(x, d_alt, color=CORAIL, alpha=0.28)
    ax.plot(x, d_alt, color=CORAIL, lw=2.2, label=f"Patients altérés ({len(scores_alteres)})")

    ymax = max(d_norm.max(), d_alt.max()) * 1.25
    ax.vlines(proba, 0, ymax * 0.88, color=couleur, lw=3.2, zorder=5)
    ax.scatter([proba], [ymax * 0.88], s=130, color=couleur, edgecolor="white", linewidth=2.5, zorder=6)
    droite = proba <= 0.62
    ax.annotate(f"Vous êtes ici\nScore : {proba:.0%}",
                xy=(proba, ymax * 0.88), xytext=(proba + (0.04 if droite else -0.04), ymax * 0.93),
                ha="left" if droite else "right", va="center", fontsize=11, fontweight="bold",
                color=couleur, zorder=7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, ymax * 1.05)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"], fontsize=9)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(TRACK)
    ax.set_xlabel("Score de risque d'altération", fontsize=9)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig


def contributions_patient(patient: pd.DataFrame) -> pd.Series:
    """Contribution de chaque variable pour CE patient (natif XGBoost, pred_contribs)."""
    dmat = xgb.DMatrix(patient, feature_names=list(patient.columns))
    contribs = model.get_booster().predict(dmat, pred_contribs=True)[0][:-1]  # sans le biais
    return pd.Series(contribs, index=[NOMS_FR[c] for c in patient.columns])


def table_html(entetes, lignes, classe_patient: bool = False) -> str:
    th = "".join(f"<th>{e}</th>" for e in entetes)
    corps = ""
    for ligne in lignes:
        cellules = ""
        for i, c in enumerate(ligne):
            cls = ' class="me"' if (classe_patient and i == 1) else ""
            cellules += f"<td{cls}>{c}</td>"
        corps += f"<tr>{cellules}</tr>"
    return f'<table class="cmp"><thead><tr>{th}</tr></thead><tbody>{corps}</tbody></table>'


def kpi(label: str, valeur, sous_texte: str, teinte: str = "") -> str:
    return h(f"""
    <div class="kpi {teinte}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{valeur}</div>
        <div class="kpi-sub">{sous_texte}</div>
    </div>""")


# ----------------------------------------------------------------------------
# HERO HEADER
# ----------------------------------------------------------------------------
st.markdown(h(f"""
<div class="hero">
    <span class="badge"><span class="dot"></span>ANALYSE EN TEMPS RÉEL • MODÈLE XGBOOST ACTIF</span>
    <div class="hero-title">🔬 Prédiction de la Qualité Spermatique par Machine Learning</div>
    <div class="hero-sub">Outil d'aide au pré-dépistage fondé sur les habitudes de vie et les antécédents,
    entraîné sur une cohorte réelle de 100 volontaires.</div>
    <div class="chips">
        <span class="chip">XGBoost</span>
        <span class="chip">UCI Fertility · N = {METRIQUES['n']}</span>
        <span class="chip">9 variables explicatives</span>
        <span class="chip">Fiabilité (AUC) {METRIQUES['auc']}</span>
    </div>
</div>"""), unsafe_allow_html=True)

tab_sim, tab_expl, tab_cohorte = st.tabs(
    ["🧪 Simulation Patient", "🧠 Explicabilité du Modèle", "📊 Exploration de la Cohorte"]
)

# ----------------------------------------------------------------------------
# ONGLET 1 : SIMULATION PATIENT
# ----------------------------------------------------------------------------
with tab_sim:
    b1, b2, _ = st.columns([1, 1, 2])
    b1.button("🟢 Profil faible risque", on_click=charger_preset, args=(PRESET_FAIBLE,),
              key="btn_low", width="stretch")
    b2.button("🔴 Profil haut risque", on_click=charger_preset, args=(PRESET_ELEVE,),
              key="btn_high", width="stretch")

    col_form, col_res = st.columns([1.2, 1], gap="large")

    with col_form:
        with st.container(key="card_form", border=False):
            st.markdown(h("""
            <div class="section-title">📋 Profil du patient</div>
            <div class="section-sub">Survolez les « ? » pour comprendre pourquoi chaque question compte.</div>"""),
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                age_ans = st.slider(
                    "Âge du patient (ans)", 27, 36, key="w_age",
                    help="La qualité des spermatozoïdes baisse progressivement avec l'âge, surtout après 35 ans. La cohorte étudiée couvre les 27 à 36 ans.")
                saison_label = st.selectbox(
                    "Saison du prélèvement", list(SAISONS), key="w_saison",
                    help="La chaleur de l'été peut réduire temporairement la production de spermatozoïdes.")
                tabac_label = st.selectbox(
                    "Tabagisme", list(TABAC), key="w_tabac",
                    help="Les études associent le tabac à une baisse du nombre et de la mobilité des spermatozoïdes.")
                alcool_label = st.selectbox(
                    "Consommation d'alcool", list(ALCOOL), key="w_alcool",
                    help="Une consommation régulière d'alcool peut dégrader la qualité du sperme ; une consommation rare a peu d'effet.")
            with c2:
                activite_label = st.selectbox(
                    "Niveau d'activité physique quotidienne", list(ACTIVITE), key="w_activite",
                    help="Rester longtemps assis réchauffe la zone des testicules, ce qui peut diminuer la qualité du sperme.")
                fievre_label = st.selectbox(
                    "Fièvre élevée au cours de l'année", list(FIEVRE), key="w_fievre",
                    help="Une forte fièvre (effet de la chaleur) peut perturber la production de spermatozoïdes pendant plusieurs semaines.")
                maladies = st.radio(
                    "Maladies infantiles (varicelle, oreillons…)", ["Non", "Oui"], horizontal=True,
                    key="w_maladies",
                    help="Certaines maladies de l'enfance, comme les oreillons, peuvent laisser des séquelles sur la fertilité.")
                trauma = st.radio(
                    "Accident ou traumatisme grave", ["Non", "Oui"], horizontal=True, key="w_trauma",
                    help="Un choc violent, surtout près des testicules, peut affecter durablement la production de spermatozoïdes.")
                chir = st.radio(
                    "Intervention chirurgicale", ["Non", "Oui"], horizontal=True, key="w_chir",
                    help="Certaines opérations (hernie, bassin, testicule) ou une anesthésie lourde peuvent influencer la fertilité.")

    # Encodage identique à l'entraînement (UCI : 0 = Oui, 1 = Non)
    age_norm = round((age_ans - 18) / 18, 2)  # échelle UCI : 18-36 ans -> 0-1
    valeur_activite, texte_activite = ACTIVITE[activite_label]

    patient_df = pd.DataFrame([{
        "Season": SAISONS[saison_label],
        "Age": age_norm,
        "Childish_diseases": 0 if maladies == "Oui" else 1,
        "Accident_trauma": 0 if trauma == "Oui" else 1,
        "Surgical_intervention": 0 if chir == "Oui" else 1,
        "High_fevers": FIEVRE[fievre_label],
        "Alcohol_consumption": ALCOOL[alcool_label],
        "Smoking_habit": TABAC[tabac_label],
        "Sitting_hours": valeur_activite,
    }])[model.get_booster().feature_names or COLONNES]

    prediction = int(model.predict(patient_df)[0])
    proba = float(model.predict_proba(patient_df)[0][1])

    if prediction == 1:
        niveau, couleur_niveau = "risk", CORAIL
        titre = "⚠️ RISQUE D'ALTÉRATION DÉTECTÉ"
        verdict_court = "risque d'altération détecté"
        reco = ("Profil présentant des facteurs de risque. "
                "<b>Orientation conseillée vers un spermogramme de contrôle.</b>")
    elif proba >= 0.30:
        niveau, couleur_niveau = "warn", AMBRE
        titre = "🟠 VIGILANCE · PROFIL À SURVEILLER"
        verdict_court = "profil à surveiller"
        reco = ("Le modèle ne détecte pas d'altération, mais la probabilité est non négligeable. "
                "<b>Un suivi des habitudes de vie est recommandé.</b>")
    else:
        niveau, couleur_niveau = "ok", EMERAUDE
        titre = "✅ PROFIL NORMAL · FAIBLE RISQUE"
        verdict_court = "profil normal"
        reco = "Aucun signal d'alerte majeur sur les habitudes de vie renseignées."

    # Valeurs du patient (lisibles) pour l'encadré clinique
    fume = {"Non-fumeur": "Non", "Occasionnel": "Oui (occasionnel)", "Quotidien": "Oui (quotidien)"}[tabac_label]
    patient_lisible = {
        "Âge moyen": f"{age_ans} ans",
        "Fumeurs (même occasionnels)": fume,
        "Temps assis par jour": texte_activite,
        "Alcool plusieurs fois par semaine ou plus": "Oui" if ALCOOL[alcool_label] <= 0.6 else "Non",
        "Fièvre élevée dans l'année": "Oui" if FIEVRE[fievre_label] < 1 else "Non",
    }
    lignes_clinique = [[k.replace("Âge moyen", "Âge"), patient_lisible[k], IND_NORMAL[k], IND_ALTERE[k]]
                       for k in IND_NORMAL]

    with col_res:
        with st.container(key="card_result", border=False):
            st.markdown(h(f"""
            <div class="section-title">📊 Résultat du modèle XGBoost</div>
            <div class="result {niveau}">
                <span class="badge light {niveau}"><span class="dot"></span>ANALYSE EN TEMPS RÉEL • MODÈLE XGBOOST ACTIF</span>
                <div class="result-title">{titre}</div>
                <div class="result-text">{reco}</div>
            </div>"""), unsafe_allow_html=True)
            afficher(dessiner_jauge(proba, couleur_niveau))

            who_pills = "".join(f'<span class="who-pill">{n} {s}</span>' for n, s in SEUILS_OMS)
            st.markdown(h(f"""
            <div class="clinic">
                <div class="clinic-title">🩺 Ce patient comparé à la cohorte réelle</div>
                {table_html(["Indicateur", "Ce patient", f"Moyenne Normaux ({METRIQUES['normaux']})",
                             f"Moyenne Altérés ({METRIQUES['alteres']})"], lignes_clinique, classe_patient=True)}
                <div class="who"><b>Pour confirmer : le spermogramme.</b> Seuils de référence de l'OMS (2021) :
                {who_pills}</div>
                <div class="note"><b>À retenir :</b> ce modèle estime un <b>risque global</b> (Normal ou Altéré) à partir
                des habitudes de vie. Il ne calcule <b>aucune</b> mobilité ni concentration : ces valeurs ne sont pas mesurées
                dans le jeu de données et ne s'obtiennent que par un spermogramme en laboratoire.
                Groupe Altéré : 12 patients seulement, moyennes indicatives.</div>
            </div>"""), unsafe_allow_html=True)
            st.markdown('<div class="disclaimer">⚕️ Outil de démonstration académique : il ne remplace '
                        'ni un spermogramme ni un avis médical.</div>', unsafe_allow_html=True)

    # Contributions par facteur (calculées une seule fois)
    try:
        contribs = contributions_patient(patient_df)
    except Exception:
        contribs = None

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.container(key="card_contrib", border=False):
            st.markdown(h("""
            <div class="section-title">🔎 Pourquoi ce résultat ?</div>
            <div class="legend">Poids de chaque facteur pour ce patient ·
            <b style="color:#EF4444">vers la droite = augmente le risque</b> ·
            <b style="color:#10B981">vers la gauche = le diminue</b></div>"""), unsafe_allow_html=True)
            if contribs is not None:
                tri = contribs.sort_values()
                couleurs = [CORAIL if v > 0 else EMERAUDE for v in tri.values]
                afficher(barres_arrondies(tri, couleurs, fmt=None, signe=True))
            else:
                st.info("Détail par facteur indisponible.")

    with right:
        with st.container(key="card_position", border=False):
            st.markdown(h(f"""
            <div class="section-title">📍 Où se situe ce patient ?</div>
            <div class="section-sub">Scores de risque des 100 patients de la cohorte réelle.</div>
            <span class="badge light here {niveau}"><span class="dot"></span>📍 Vous êtes ici · Score : {proba:.0%}</span>"""),
                        unsafe_allow_html=True)
            afficher(courbe_positionnement(proba, couleur_niveau))

            # ---- Analyse automatique (3 lignes) ----
            etats = {
                "Saison": saison_label.split(" (")[0].lower(),
                "Âge": f"{age_ans} ans",
                "Maladies infantiles": maladies.lower(),
                "Accident / traumatisme": trauma.lower(),
                "Intervention chirurgicale": chir.lower(),
                "Fièvres élevées": fievre_label.lower(),
                "Alcool": alcool_label.split(" (")[0].lower(),
                "Tabagisme": tabac_label.lower(),
                "Activité quotidienne": texte_activite,
            }

            if contribs is not None:
                facteurs_risque = contribs[contribs > 0].sort_values(ascending=False).head(2)
                facteurs_protect = contribs[contribs < 0].sort_values().head(2)
                txt_risque = ", ".join(f"<b>{k}</b> ({etats[k]})" for k in facteurs_risque.index) or "aucun facteur aggravant majeur"
                txt_protect = ", ".join(f"<b>{k}</b> ({etats[k]})" for k in facteurs_protect.index) or "aucun facteur protecteur dominant"
            else:
                txt_risque, txt_protect = "plusieurs paramètres cumulés", "un mode de vie globalement équilibré"

            conseil_court = (
                "Réduire la sédentarité (pauses actives toutes les heures) et limiter le tabac ou l'alcool permet d'améliorer le profil."
                if prediction == 1 or proba >= 0.30
                else "Maintenir une activité physique régulière et éviter l'exposition prolongée à la chaleur préserve ce bon équilibre."
            )

            st.markdown(h(f"""
            <div class="analysis">
                <div><b>1. Diagnostic :</b> Score estimé à <b>{proba:.0%}</b> ({verdict_court}).</div>
                <div><b>2. Facteurs clés :</b> Poussé vers le risque par {txt_risque} ; tempéré par {txt_protect}.</div>
                <div><b>3. Conseil pratique :</b> {conseil_court}</div>
            </div>"""), unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# ONGLET 2 : EXPLICABILITÉ DU MODÈLE
# ----------------------------------------------------------------------------
with tab_expl:
    importances = pd.Series(
        model.feature_importances_,
        index=[NOMS_FR[c] for c in COLONNES],
    ).sort_values()

    e1, e2 = st.columns([1.3, 1], gap="large")
    with e1:
        with st.container(key="card_imp", border=False):
            st.markdown(h("""
            <div class="section-title">🧠 Quelles variables pèsent le plus dans le modèle ?</div>
            <div class="section-sub">Importance globale mesurée par gain lors de l'entraînement XGBoost.</div>"""),
                        unsafe_allow_html=True)
            n = len(importances)
            couleurs = [lerp_hex("#8DB8F2", BLEU, i / max(n - 1, 1)) for i in range(n)]
            afficher(barres_arrondies(importances, couleurs, "{:.1%}"))

    with e2:
        with st.container(key="card_lecture", border=False):
            st.markdown('<div class="section-title">📖 Interprétation simple & limites</div>', unsafe_allow_html=True)
            top3 = importances.sort_values(ascending=False).head(3)
            for nom, val in top3.items():
                st.markdown(f"- **{nom}** : **{val:.1%}** du poids décisionnel")
            st.markdown(
                "Dans la littérature médicale (Zhou *et al.*, 2022, 5 109 patients), le **tabagisme**, "
                "l'**âge** et les antécédents ressortent également avec des performances comparables "
                f"(AUC autour de 0,65–0,70 contre **{METRIQUES['auc']}** ici)."
            )
            st.markdown(
                "**Transparence méthodologique :** avec 100 volontaires dont 12 cas altérés, "
                "cet outil sert de **prototype de pré-dépistage non invasif** et ne remplace pas un examen biologique."
            )

# ----------------------------------------------------------------------------
# ONGLET 3 : EXPLORATION DE LA COHORTE
# ----------------------------------------------------------------------------
with tab_cohorte:
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Volontaires étudiés", METRIQUES["n"],
                    f"{METRIQUES['normaux']} Normaux / {METRIQUES['alteres']} Altérés"), unsafe_allow_html=True)
    k2.markdown(kpi("Fiabilité ROC-AUC", METRIQUES["auc"], f"Validation croisée ({METRIQUES['auc_std']})", "amber"),
                unsafe_allow_html=True)
    k3.markdown(kpi("Précision globale", METRIQUES["acc"], METRIQUES["acc_detail"], "green"),
                unsafe_allow_html=True)
    k4.markdown(kpi("Détection cas altérés", METRIQUES["recall"], "Rappel sur la classe minoritaire", "red"),
                unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    g1, g2 = st.columns([1, 1.4], gap="large")
    with g1:
        with st.container(key="card_repart", border=False):
            st.markdown(h("""
            <div class="section-title">🧬 Répartition des diagnostics réels</div>
            <div class="section-sub">Déséquilibre naturel corrigé par pondération (scale_pos_weight).</div>"""),
                        unsafe_allow_html=True)
            comptes = df["target"].value_counts().sort_index()
            valeurs = [int(comptes.get(0, 0)), int(comptes.get(1, 0))]
            fig, ax = figure_transparente((4.2, 3.3))
            for i, (v, c) in enumerate(zip(valeurs, [EMERAUDE, CORAIL])):
                ax.plot([i, i], [0, v], lw=52, color=c, solid_capstyle="round")
                ax.text(i, v + max(valeurs) * 0.04, str(v), ha="center", fontsize=14,
                        fontweight="bold", color=MARINE)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Normal (88 %)", "Altéré (12 %)"], fontsize=11)
            ax.tick_params(axis="x", length=0)
            ax.set_yticks([])
            ax.set_xlim(-0.7, 1.7)
            ax.set_ylim(0, max(valeurs) * 1.2)
            fig.tight_layout()
            afficher(fig)

    with g2:
        with st.container(key="card_moy", border=False):
            st.markdown(h("""
            <div class="section-title">📐 Comparaison claire des deux groupes</div>
            <div class="section-sub">Indicateurs traduits en langage courant (sans valeurs normalisées).</div>"""),
                        unsafe_allow_html=True)
            lignes_cohorte = [[k, IND_NORMAL[k], IND_ALTERE[k]] for k in IND_NORMAL]
            st.markdown(table_html(["Indicateur", "Groupe Normal (88)", "Groupe Altéré (12)"], lignes_cohorte),
                        unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    with st.expander("🔍 Explorer les 100 volontaires réels (version décodée et lisible)"):
        st.dataframe(decoder_cohorte(df), width="stretch")