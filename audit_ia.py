import os

import joblib
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

# 1. Chargement robuste des variables d'environnement (cible le dossier du script)
dossier_actuel = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(dossier_actuel, ".env")) 

# Initialisation du client Groq
client = Groq()
modele = joblib.load("modele_carbone.pkl")

# 3. On simule un nouveau projet qui vient d'arriver sur notre site web
# Exemple : Une surface géante (3000 hectares) pour un budget ridicule (12000$) sur 2 ans
nouveau_projet = pd.DataFrame([[3000, 12000, 2]], columns=['surface_hectares', 'budget_usd', 'duree_annees'])

# 4. Le Machine Learning prend sa décision
prediction = modele.predict(nouveau_projet)

if prediction[0] == 1:
    statut_ml = "ARNAQUE/SUSPECT"
else:
    statut_ml = "FIABLE/VALIDE"

print(f"--- [ML] Analyse statistique : Projet jugé {statut_ml} ---")
print("Demande d'audit détaillée à l'IA en cours...\n")

# 5. On prépare le message pour le LLM (Llama 3)
prompt = f"""
Tu es un expert en finance durable et auditeur de crédits carbone pour une grande banque.
Notre modèle algorithmique vient de classer un projet comme : {statut_ml}.

Voici les données techniques du projet :
- Surface : 3000 hectares
- Budget demandé : 12000 $
- Durée du projet : 2 ans

Rédige un court paragraphe d'audit (environ 4-5 lignes) à destination du comité d'investissement pour expliquer pourquoi ce projet est une arnaque évidente sur le plan financier et écologique, et conseille-leur de rejeter la demande. Sois professionnel et percutant.
"""

# 6. Appel de l'IA de Groq
completion = client.chat.completions.create(
    model="llama-3.1-8b-instant", 
    messages=[{"role": "user", "content": prompt}],
    temperature=0.7
)

# 7. Affichage du rapport
print("--- [IA] Rapport d'Audit Généré : ---")
print(completion.choices[0].message.content)

## python audit_ia.py pour run