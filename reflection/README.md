# Une sonde, deux problèmes inverses

Complément autonome au [benchmark de transmission](https://github.com/hacheleroy/US-speed-of-sound). Ce dossier peut être placé à la racine du dépôt sous le nom reflection. Les calculs n'importent aucun fichier du dépôt. Le PDF donne la dérivation et les résultats des expériences du 22 décembre 2026.

**Premier constat.** Sur un point isolé, le temps central seul donne z/c. L'ouverture sépare les paramètres en milieu homogène. Pour une carte, même une grande ouverture ne voit pas un contraste haut–bas de moyenne nulle si toutes les cibles sont au fond.

## Reproduire sur CPU

Depuis ce dossier, avec Python 3.12 (testé sur 3.12.16), créer un environnement virtuel puis lancer sous Linux ou macOS

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh run.sh
```

Sous Windows, exécuter les commandes Python de run.sh dans le même ordre avec OPENBLAS_NUM_THREADS=1. Les scripts réécrivent les fichiers du sous-dossier results. La quadrature 3D de lateral.py est l'étape la plus lente (environ 4 min 38 s ici, raffinement inclus). Les tests seuls se lancent avec `python -m unittest -v`. Pour recréer les figures à partir des données livrées, exécuter uniquement `python figures.py`. Pour compiler la note, lancer deux fois `pdflatex Reflection.tex` depuis ce dossier avec une distribution TeX Live et Latin Modern. Les valeurs des tableaux dans le texte sont celles de la version fournie. Si les paramètres changent, réviser ces tableaux depuis les CSV.

## Que contiennent les calculs ?

- **echo.py** génère 256 cibles (graine 221226) et les IQ spectraux de 16 traces, chacune à 9 fréquences. Une unité de réflectivité donne une énergie de signal par trace de 1. Le bruit circulaire a une variance complexe de 1/16 par coefficient, soit un rapport d'énergie moyen signal/bruit de 16/9 par trace. Les positions des éléments sont en mm, le temps en µs, les fréquences en MHz, la vitesse en m/s. La profondeur vaut c t/2000 en mm. Les fréquences intègrent la porteuse de 5 MHz. Aucun faisceau, filtrage temporel ou fichier RF n'intervient. Le spectre connu et l'horloge sont communs. Aucune atténuation géométrique ou dépendance angulaire de la réflectivité n'est modélisée.
- **lateral.py** réutilise exactement les mêmes mesures que le cas mono30/x100um en laissant x libre dans une fenêtre de ±150 µm. Il intègre x et t par quadrature au point milieu en stabilisant les sommes avec le maximum des logarithmes. Les estimateurs sont les moyennes marginales de c, z, x et du coefficient complexe conditionnel. Les bornes à 2,5 et 97,5 % interpolent linéairement dans les cellules de la grille. Les positions et vitesses simulées sont continues. La profondeur n'a pas de loi uniforme indépendante de c. Le centre répété n'informe donc pas c. La fenêtre de temps suppose un repérage préalable de la cible. Un décalage indépendant par canal de phase gaussienne de 0,5 rad d'écart-type sert de test séparé (graine 221228).
- **overlap.py** calcule les deux valeurs propres de la covariance conditionnelle des réflectivités pour une paire sur l'axe à vitesse et positions connues. Il n'y a pas de détection ni d'inversion conjointe de deux positions.
- **local_map.py** utilise la même loi gaussienne spatiale que la [simulation en transmission](https://github.com/hacheleroy/US-speed-of-sound/blob/main/tomography.py). Les 16 abscisses sont 1,3,...,31 mm sur [0,32]. La sonde est centrée à 16 mm. Les cibles sont soit toutes à 32 mm, soit successivement à 8,16,24,32 mm, motif répété quatre fois. Leurs coordonnées de référence et les associations sont fournies au modèle. On élimine les deux déplacements infinitésimaux libres par cible y compris au fond, avec prolongement homogène local. C'est une analyse de sensibilité, distincte d'une recherche globale des positions. Les 256 couples trace-cible sont présumés séparables même s'ils peuvent coïncider en temps. Les observations sont simulées dans l'espace projeté avec bruit normal unité, pas en propageant les IQ à travers une carte. Les 256 champs et le bruit sont tirés avec la graine 221236. Les gros écarts de phase ne satisfont pas nécessairement la linéarisation. On compare donc les géométries dans ce modèle seulement.
- **stats.py** effectue 5 000 tirages bootstrap d'indices d'essais avec remise, identiques dans les deux bras (graine 221276). Les bornes sont les percentiles 2,5 et 97,5 des différences de RMSE. **figures.py** produit trois figures en PDF vectoriel et PNG.
- **test_echo.py** contrôle l'ambiguïté d'échelle, la réciprocité, l'inversion parabolique, la loi uniforme au centre, une densité complexe calculée par inversion directe, un cas 3D, la projection de Fisher, les longueurs et dérivées, les rangs et directions invisibles, le recouvrement et la covariance. Certains tests couvrent plusieurs propriétés.

## Lire les sorties

| Fichier dans results | Contenu |
|---|---|
| iq.csv, trials.csv | Synthèse et 256 essais par scénario, x supposé nul |
| joint.csv, joint_trials.csv | Cas décalé, x inconnu |
| paired.csv, amplitude.csv | Différences appariées et poids des échos faibles |
| refinement.csv, joint_refinement.csv | Écart maximal de moyenne avec une grille plus fine sur 12 ou 6 premiers essais |
| overlap.csv | Cohérence des signatures et variances de réflectivité |
| local.csv | 30 expériences de carte, avec positions libres ou connues et deux modèles de réflectivité |
| marginals.npz, map_sd.npz | Masses marginales du premier essai et cartes d'écart-type, spectres singuliers |
| principle, sensitivity, maps | Figures de la note aux formats PDF et PNG |

Dans iq.csv, rmse_c, median_ae, p90_ae, bias et width sont en m/s, rmse_z en mm, rmse_alpha en amplitude complexe. Les colonnes coverage et outlier20 sont des fractions. Dans local.csv, free_xy=1 élimine les coordonnées et free_xy=0 les fixe. common partage un coefficient par cible, independent autorise un coefficient par cible et par trace, dans les deux cas commun aux fréquences. rank est le rang de H au seuil absolu 1e-8, dof la trace de GH pour le gain G, contrast_norm la norme de Hv pour v=±1 µs/m. depth_ratio et lateral_ratio sont des rapports d'écarts-types, pas de variances. La RMSE de carte est une moyenne de RMSE spatiales, se son erreur standard. Les rapports d'incertitude et le rang ne dépendent pas des réalisations.

## Limites et prochain test

Le résultat non linéaire concerne une vitesse scalaire. Le calcul de carte fournit une référence locale optimiste. Aucune acquisition expérimentale, aucun volume de données externes ni aucun signal RF réaliste n'entre dans ces résultats. Pour la suite, superposer deux échos sans étiquettes, puis faire varier la densité de diffuseurs. Conserver des couples Tx/Rx hors inversion pour contrôler la phase prédite. Comparer les retards et la couverture sous un autre simulateur avant d'extrapoler les valeurs de RMSE. Les pistes citées dans la note sont [Stähli et coll., 2020](https://doi.org/10.1016/j.ultras.2020.106168) et [NV-Raw2Insights-US](https://huggingface.co/datasets/nvidia/NV-Raw2Insights-US).
