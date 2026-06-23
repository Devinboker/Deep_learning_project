# Projet Deep Learning - EMSI

Ce dépôt contient une base complète et débutant-friendly pour le projet de fin de module.

## Parties couvertes

1. **Partie I - MLP / PyTorch**
   - Dataset tabulaire réel: Breast Cancer Wisconsin.
   - Deux MLP: `nn.Sequential` et classe personnalisée.
   - Initialisations: gaussienne, constante, Xavier.
   - Sauvegarde/rechargement du meilleur modèle.
   - Accuracy, precision, recall, F1-score, matrice de confusion.

2. **Partie II - CNN / Images**
   - Dataset image réel: sklearn Digits, chiffres manuscrits 8x8.
   - Corrélation croisée 2D, max-pooling, average-pooling faits à la main.
   - Comparaison MLP vs CNN.
   - Expériences: padding, stride, pooling, nombre de filtres, convolution 1x1.
   - Visualisation de cartes de caractéristiques.

3. **Partie III - RNN / LSTM / GRU / Seq2Seq**
   - Modèle de langage simple avec RNN, LSTM et GRU.
   - Perplexité, gradient clipping.
   - Mini système Seq2Seq anglais vers français.
   - Décodage glouton et beam search.
   - Le script utilise un petit corpus intégré pour tester le code. Pour le rendu final, remplace-le par un vrai fichier Tatoeba/fra-eng dans `data/fra-eng/fra.txt`.

## Installation

```powershell
python -m pip install -r requirements.txt
```

## Lancer tout le projet

```powershell
python run_all.py
```

Les résultats seront générés dans `outputs/`:

- `outputs/metrics/`: tableaux CSV et JSON.
- `outputs/figures/`: courbes, matrices de confusion, cartes de caractéristiques.
- `outputs/models/`: modèles sauvegardés.

## Conseil pour le rapport

Utilise `rapport_projet.md` comme squelette. Après exécution, complète les sections avec les métriques obtenues dans `outputs/metrics/`.

