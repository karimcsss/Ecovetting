import pandas as pd

# 1. Charger csv
df = pd.read_csv('projets_carbone.csv')

# 2. Afficher un message de bienvenue 
print("--- Analyseur EcoVetting initialisé avec succès ! ---\n")

# 3. Regarder la taille de nos données
nb_projets = len(df)
print(f"Nombre total de projets analysés : {nb_projets}")

# 4. Calculer le nombre d'arnaques 
nb_arnaques = df['est_une_arnaque'].sum()
print(f"Nombre de projets suspects (arnaques) détectés : {nb_arnaques}")

# 5. Afficher les 5 premières lignes 
print("\nAperçu des 5 premiers projets :")
print(df.head())

# python analyser_data.py pour run
