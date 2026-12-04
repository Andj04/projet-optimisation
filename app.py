"""Interface de visualisation interactive.  Lancer avec :  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Livraison par drone", layout="wide")
st.title("Optimisation d'une mission de livraison par drone")

pages = [
    st.Page("pages_app/page_glouton.py", title="Q1-Q3 · Gloutons", default=True),
    st.Page("pages_app/page_modelisation.py", title="Q4-Q6 · Modélisation"),
    st.Page("pages_app/page_recherche_locale.py", title="Q7-Q11 · Recherche locale"),
    st.Page("pages_app/page_recuit.py", title="Q12-Q15 · Recuit simulé"),
    st.Page("pages_app/page_genetique.py", title="Q16-Q25 · Algorithme génétique"),
    st.Page("pages_app/page_comparaison.py", title="Comparaison des méthodes"),
]
st.navigation(pages).run()
