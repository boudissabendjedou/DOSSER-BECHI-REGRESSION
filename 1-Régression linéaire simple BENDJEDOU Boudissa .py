import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Charger les données
df = pd.read_csv('homework.csv')

# Vérifier les données
print("Aperçu des données :")
print(df[['lotsize', 'price']].head())

# Sélectionner les variables
X = df[['lotsize']].values  # Variable indépendante
y = df['price'].values      # Variable dépendante

# Créer et entraîner le modèle de régression linéaire
model = LinearRegression()
model.fit(X, y)

# Obtenir les paramètres du modèle
slope = model.coef_[0]
intercept = model.intercept_
r_squared = model.score(X, y)

# Faire des prédictions
y_pred = model.predict(X)

# Calculer les métriques supplémentaires
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

# Afficher les résultats
print("\n" + "="*50)
print("RÉSULTATS DE LA RÉGRESSION LINÉAIRE SIMPLE")
print("="*50)
print(f"Équation de la droite : price = {slope:.2f} * lotsize + {intercept:.2f}")
print(f"Coefficient de détermination (R²) : {r_squared:.4f}")
print(f"Erreur quadratique moyenne (MSE) : {mse:.2f}")
print(f"Racine de l'erreur quadratique moyenne (RMSE) : {rmse:.2f}")
print(f"Pente (coefficient) : {slope:.4f}")
print(f"Ordonnée à l'origine : {intercept:.2f}")

# Visualisation
plt.figure(figsize=(12, 6))

# Graphique 1 : Nuage de points avec droite de régression
plt.subplot(1, 2, 1)
plt.scatter(X, y, alpha=0.6, color='blue', s=20, label='Données réelles')
plt.plot(X, y_pred, color='red', linewidth=2, label='Droite de régression')
plt.xlabel('Taille du lot (lotsize)')
plt.ylabel('Prix (price)')
plt.title('Régression Linéaire Simple: Price vs Lotsize')
plt.legend()
plt.grid(True, alpha=0.3)

# Graphique 2 : Résidus
plt.subplot(1, 2, 2)
residuals = y - y_pred
plt.scatter(y_pred, residuals, alpha=0.6, color='green', s=20)
plt.axhline(y=0, color='red', linestyle='--', linewidth=1)
plt.xlabel('Valeurs prédites')
plt.ylabel('Résidus')
plt.title('Analyse des résidus')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Exemple de prédiction pour différentes tailles de lot
sample_lotsizes = [3000, 5000, 8000, 10000]
print("\n" + "="*50)
print("EXEMPLES DE PRÉDICTIONS")
print("="*50)

for lotsize in sample_lotsizes:
    predicted_price = model.predict([[lotsize]])[0]
    print(f"Pour une taille de lot de {lotsize}, le prix prédit est : ${predicted_price:.2f}")

# Analyse statistique supplémentaire
print("\n" + "="*50)
print("ANALYSE STATISTIQUE SUPPLÉMENTAIRE")
print("="*50)
print(f"Corrélation entre lotsize et price : {df['lotsize'].corr(df['price']):.4f}")
print(f"Moyenne de lotsize : {df['lotsize'].mean():.2f}")
print(f"Moyenne de price : ${df['price'].mean():.2f}")
print(f"Écart-type de lotsize : {df['lotsize'].std():.2f}")
print(f"Écart-type de price : ${df['price'].std():.2f}")