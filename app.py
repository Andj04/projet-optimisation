"""Interface de visualisation interactive.  Lancer avec :  streamlit run app.py"""
import os

import streamlit as st

ICI = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Livraison par drone", page_icon=os.path.join(ICI, "assets", "icone.svg"),
                   layout="wide")
st.logo(os.path.join(ICI, "assets", "logo.svg"), size="large",
        icon_image=os.path.join(ICI, "assets", "icone.svg"))

# Quelques retouches visuelles globales (largeur, espacements, indicateurs)
st.html("""<style>
.block-container {max-width: 1380px; padding-top: 4.2rem; padding-bottom: 3rem;}
[data-testid="stMetricValue"] {font-weight: 600; font-size: 1.65rem;}
[data-testid="stMetricLabel"] p {color: #64748b; font-size: .85rem;}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: .4rem;}
[data-testid="stTabs"] button p {font-weight: 500;}
[data-testid="stSidebar"] h3 {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;
                               color: #64748b; margin-top: .6rem;}
</style>""")

pages = {
    "": [st.Page("pages_app/page_accueil.py", title="Accueil", icon=":material/home:", default=True)],
    "Méthodes": [
        st.Page("pages_app/page_glouton.py", title="Gloutons", icon=":material/bolt:"),
        st.Page("pages_app/page_recherche_locale.py", title="Recherche locale",
                icon=":material/trending_up:"),
        st.Page("pages_app/page_recuit.py", title="Recuit simulé",
                icon=":material/local_fire_department:"),
        st.Page("pages_app/page_genetique.py", title="Algorithme génétique",
                icon=":material/genetics:"),
        st.Page("pages_app/page_hybride.py", title="Méthode hybride", icon=":material/hub:"),
    ],
    "Analyse": [
        st.Page("pages_app/page_comparaison.py", title="Comparer sur une instance",
                icon=":material/compare_arrows:"),
        st.Page("pages_app/page_bilan.py", title="Bilan toutes instances",
                icon=":material/leaderboard:"),
    ],
    "Présentation": [
        st.Page("pages_app/page_presentation.py", title="Génétique partiel et hybride",
                icon=":material/slideshow:"),
    ],
}
st.navigation(pages, position="top").run()
