import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# 1. Charger les données
df = pd.read_csv("projets_carbone.csv")

# 2. Préparer les données (On sépare les fonctionnalités de la réponse)
# Pour débuter, on utilise uniquement les colonnes numériques : surface, budget, duree
X = df[['surface_hectares', 'budget_usd', 'duree_annees']] # Les indices que l'IA va regarder
y = df['est_une_arnaque']                                 # Ce que l'IA doit deviner

print("--- Entraînement du modèle EcoVetting ---")

# 3. Créer et entraîner le modèle (L'arbre de décision)
modele = DecisionTreeClassifier(max_depth=3, random_state=42)
modele.fit(X, y)

print("Modèle entraîné avec succès !")

# 4. Sauvegarder le modèle dans un fichier "cerveau"
joblib.dump(modele, "modele_carbone.pkl")
print("Le modèle a été sauvegardé sous le nom : modele_carbone.pkl")

# 5. Petit test en direct avec un projet inventé !
# Disons un projet de 4000 hectares avec seulement 10 000$ de budget sur 2 ans
projet_test = pd.DataFrame([[4000, 10000, 2]], columns=['surface_hectares', 'budget_usd', 'duree_annees'])
prediction = modele.predict(projet_test)

print("\n--- Test de prédiction en direct ---")
print(f"Test sur un projet suspect (4000ha, 10k$, 2 ans)...")
if prediction[0] == 1:
    print("Résultat de l'IA : ⚠️ ATTENTION, ce projet ressemble à une ARNAQUE !")
else:
    print("Résultat de l'IA : ✅ Projet validé, il semble fiable.")
    
# python entrainer_modele.py pour run