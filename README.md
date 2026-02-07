# TrafficAI - Prediction Intelligente du Trafic Routier

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)
![ML](https://img.shields.io/badge/ML-RandomForest-orange.svg)

## Description

Application web intelligente pour la prediction du trafic routier utilisant le Machine Learning.

**Projet de Recherche:** *Approche intelligente pour la prediction du trafic routier*

## Fonctionnalites

- **Prediction ML:** Modele Random Forest Regressor entraine sur 48,000+ donnees
- **Interface Moderne:** Design responsive avec theme clair/sombre
- **Conditions Multiples:** Selection de plusieurs conditions meteo
- **Recommandations:** Conseils personnalises selon le niveau de trafic
- **Offline-Friendly:** Fonctionne localement sans connexion internet

## Technologies

- **Backend:** Flask (Python)
- **ML:** Scikit-learn (RandomForestRegressor)
- **Frontend:** HTML5, CSS3, JavaScript
- **Dataset:** Metro Interstate Traffic Volume (UCI ML Repository)

## Installation

```bash
# Cloner le repository
git clone https://github.com/YOUR_USERNAME/traffic-prediction.git
cd traffic-prediction

# Installer les dependances
pip install flask pandas numpy scikit-learn joblib

# Lancer l'application
cd flask_app
python app.py
```

## Utilisation

1. Ouvrir http://localhost:5000 dans votre navigateur
2. Configurer les parametres temporels (heure, jour, mois)
3. Selectionner les conditions meteo
4. Cliquer sur "Predire le Trafic"
5. Visualiser les resultats et recommandations

## Structure du Projet

```
Project/
├── flask_app/
│   ├── app.py              # Application Flask
│   ├── static/
│   │   └── style.css       # Styles CSS
│   ├── templates/
│   │   └── index.html      # Template HTML
│   ├── traffic_model.pkl   # Modele ML
│   └── weather_encoder.pkl # Encodeur meteo
├── starter-code.ipynb      # Notebook d'entrainement
├── Metro_Interstate_Traffic_Volume.csv  # Dataset
└── README.md
```

## Performance du Modele

| Metrique | Valeur |
|----------|--------|
| MAE      | ~245   |
| RMSE     | ~444   |
| R²       | ~0.85  |

## Auteurs

Projet de recherche academique - Master Big Data

## License

MIT License
