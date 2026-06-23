# Guide débutant pour finir le projet

## 1. Ce que tu as déjà

Le projet contient:

- `run_all.py`: script principal exécutable demandé dans les livrables.
- `src/`: code PyTorch des trois parties.
- `rapport_projet.md`: squelette du rapport scientifique.
- `outputs/`: résultats générés après exécution.

## 2. Commande à lancer

Depuis ce dossier:

```powershell
python run_all.py
```

## 3. Où trouver les résultats

### Partie I - MLP

- Métriques: `outputs/metrics/part1_mlp_results.csv`
- Courbe: `outputs/figures/part1_mlp_history.png`
- Matrice de confusion: `outputs/figures/part1_mlp_confusion.png`
- Modèle sauvegardé: `outputs/models/best_mlp_breast_cancer.pt`
- Inspection des paramètres: `outputs/metrics/part1_parameter_inspection.json`

### Partie II - CNN

- Métriques: `outputs/metrics/part2_cnn_results.csv`
- Opérations manuelles: `outputs/metrics/part2_manual_operations.json`
- Courbe: `outputs/figures/part2_cnn_history.png`
- Matrice de confusion: `outputs/figures/part2_cnn_confusion.png`
- Cartes de caractéristiques: `outputs/figures/part2_feature_maps.png`

### Partie III - Séquences

- RNN/LSTM/GRU: `outputs/metrics/part3_language_model_results.csv`
- Exemples Seq2Seq: `outputs/metrics/part3_seq2seq_examples.csv`
- Courbes: `outputs/figures/part3_gru_lm_history.png` et `outputs/figures/part3_seq2seq_history.png`

## 4. Point important pour le rendu final

Pour la partie III, le code fonctionne avec un petit corpus intégré afin que tu puisses tester sans téléchargement. Pour un rendu plus académique, ajoute un vrai corpus parallèle anglais-français:

1. Crée le dossier `data/fra-eng/`.
2. Ajoute un fichier `fra.txt`.
3. Le format attendu est une ligne par paire:

```text
english sentence<TAB>phrase francaise
```

Ensuite relance:

```powershell
python run_all.py
```

## 5. Comment compléter le rapport

Dans `rapport_projet.md`, remplace les phrases "Compléter..." par:

- les meilleures lignes des fichiers CSV;
- une capture ou insertion des figures PNG;
- une interprétation personnelle: pourquoi tel modèle marche mieux, quelles limites, quelles observations.

Le professeur insiste sur l'analyse critique: ne mets pas seulement les métriques, explique-les.

