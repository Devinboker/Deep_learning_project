# Rapport scientifique - Projet Deep Learning

## Introduction

Ce projet étudie l'adaptation des architectures de deep learning à trois types de données: tabulaires, images et séquences textuelles. L'objectif est de montrer pourquoi un MLP, un CNN et des modèles récurrents ne répondent pas aux mêmes contraintes de représentation.

## Partie I - MLP sur données tabulaires

### Objectif

Classer des observations tabulaires à l'aide d'un perceptron multicouche.

### Dataset

Dataset utilisé: Breast Cancer Wisconsin. Il s'agit d'un dataset réel de classification binaire, composé de mesures numériques décrivant des cellules tumorales.

### Préparation des données

Les variables ont été séparées en ensembles apprentissage, validation et test. Les features numériques ont été standardisées avec `StandardScaler`, car un MLP est sensible à l'échelle des variables.

### Méthodologie

Deux implémentations ont été comparées:

- un MLP avec `nn.Sequential`;
- un MLP sous forme de classe héritant de `nn.Module`.

Trois initialisations ont été testées: gaussienne, constante et Xavier. Le meilleur modèle a été sauvegardé puis rechargé avec `state_dict`.

### Résultats

Compléter à partir de `outputs/metrics/part1_mlp_results.csv`.

### Analyse critique

Un MLP est pertinent lorsque les données sont déjà représentées sous forme de vecteurs numériques propres. Il peut apprendre des interactions non linéaires entre variables, mais il ne possède pas de biais architectural spécifique pour exploiter une structure spatiale ou temporelle. Sa performance dépend donc fortement de la qualité du prétraitement, de la normalisation et du choix des hyperparamètres.

### Question de synthèse

Un MLP bien paramétré constitue une solution pertinente pour une classification tabulaire réelle lorsque les variables explicatives sont informatives et correctement normalisées. Ses limites apparaissent lorsque les données possèdent une structure locale, hiérarchique ou séquentielle que le MLP ne modélise pas explicitement.

## Partie II - CNN sur images

### Objectif

Comparer un MLP et un CNN sur des images de chiffres manuscrits.

### Dataset

Dataset utilisé: sklearn Digits, un dataset réel d'images 8x8 de chiffres manuscrits.

### Fondements théoriques

Un MLP traite une image comme un vecteur plat, ce qui détruit la structure spatiale des pixels. Un CNN exploite trois idées essentielles: localité, partage des poids et hiérarchie des représentations.

### Opérations manuelles

Les fonctions `corr2d`, `pool2d` en max-pooling et average-pooling ont été codées à la main, puis comparées aux opérations PyTorch. Les résultats sont sauvegardés dans `outputs/metrics/part2_manual_operations.json`.

### Expériences

Les expériences testent l'influence du padding, du type de pooling, du nombre de filtres et de la convolution 1x1. Les résultats sont dans `outputs/metrics/part2_cnn_results.csv`.

### Analyse critique

Le CNN est généralement plus pertinent que le MLP pour les images, car il conserve les relations locales entre pixels. Le padding influence la conservation des bords, le stride contrôle la résolution spatiale, le pooling réduit la dimension et améliore parfois la robustesse, tandis que le nombre de filtres augmente la capacité de représentation.

### Question de synthèse

Un CNN est plus adapté qu'un MLP car il intègre directement la géométrie de l'image. Les choix de padding, stride, pooling et profondeur modifient le compromis entre information conservée, coût de calcul, capacité du modèle et risque de surapprentissage.

## Partie III - RNN, LSTM, GRU et Seq2Seq

### Objectif

Étudier des modèles récurrents pour la modélisation de séquences, puis construire un mini système encodeur-décodeur.

### Dataset

Le script peut utiliser un fichier réel Tatoeba/fra-eng placé dans `data/fra-eng/fra.txt`. En absence de ce fichier, il utilise un corpus intégré de démonstration pour valider le fonctionnement du code.

### Modèle de langage

Un modèle de langage estime la probabilité d'une séquence par factorisation:

`P(w1, ..., wn) = P(w1) * P(w2 | w1) * ... * P(wn | w1, ..., w(n-1))`

La perplexité mesure l'incertitude moyenne du modèle: plus elle est faible, meilleur est le modèle.

### Comparaison RNN/LSTM/GRU

Compléter avec `outputs/metrics/part3_language_model_results.csv`.

### Seq2Seq

Un encodeur GRU transforme la phrase source en état caché. Un décodeur GRU génère ensuite la phrase cible. Deux stratégies de décodage sont comparées: greedy decoding et beam search.

### Analyse critique

Un RNN simple peut modéliser une dépendance temporelle courte, mais il souffre souvent de gradients instables et de difficultés à mémoriser un contexte long. Les LSTM et GRU améliorent cette mémoire grâce à des mécanismes de portes. Le schéma Seq2Seq devient nécessaire lorsqu'il faut transformer une séquence d'entrée en une autre séquence de longueur potentiellement différente.

### Question de synthèse

Les architectures récurrentes sont utiles pour les séquences car elles traitent les éléments dans l'ordre et propagent une mémoire interne. Le passage du RNN au LSTM/GRU se justifie par la stabilité et la mémoire, tandis que le passage au Seq2Seq se justifie par les tâches de traduction ou génération conditionnelle.

## Discussion transversale finale

Le deep learning adapte ses architectures à la structure des données. Les données tabulaires sont représentées par des vecteurs de variables, ce qui rend le MLP approprié. Les images possèdent une structure spatiale locale; les CNN exploitent cette géométrie par convolution et pooling. Les séquences textuelles possèdent une dépendance temporelle; les RNN, LSTM, GRU et Seq2Seq exploitent l'ordre et le contexte. Ainsi, même si le paradigme général reste supervisé, l'architecture doit changer selon la nature de l'information à apprendre.

## Conclusion

Ce projet montre que la performance en deep learning ne dépend pas seulement de la taille du modèle, mais surtout de l'adéquation entre architecture, données et objectif. Une bonne démarche expérimentale doit combiner théorie, implémentation, comparaison quantitative et interprétation critique.

