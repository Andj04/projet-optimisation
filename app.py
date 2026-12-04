"""Interface de visualisation interactive.  Lancer avec :  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Livraison par drone", layout="wide")
st.title("Optimisation d'une mission de livraison par drone")

pages = [
    st.Page("pages_app/page_glouton.py", title="1 · Gloutons (Q1-Q3)", default=True),
    st.Page("pages_app/page_recherche_locale.py", title="2 · Recherche locale (Q4-Q11)"),
    st.Page("pages_app/page_recuit.py", title="3 · Recuit simulé (Q12-Q15)"),
    st.Page("pages_app/page_genetique.py", title="4 · Algorithme génétique (Q16-Q25)"),
    st.Page("pages_app/page_comparaison.py", title="Comparaison des méthodes (Q26-Q27)"),
]
st.navigation(pages).run()
