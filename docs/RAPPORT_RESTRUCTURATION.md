# Rapport de restructuration et de non-régression

Date de validation : 2 décembre 2026. Branche : `main`.

## Audit initial

Le projet était fonctionnel, mais huit modules Python, trois fichiers du modèle
et onze résultats scientifiques étaient mélangés à la racine. L'API exposait
treize endpoints et conservait une ancienne enveloppe asynchrone A3 alors que le
workflow définitif utilisait uniquement `/a3/train-sync`.

Classification retenue :

1. fonctionnement : modules Python, modèle final, partitions, workflow définitif ;
2. reproductibilité : meilleure configuration, plan final, versions et dépendances Colab ;
3. traçabilité scientifique : expériences, métriques, rapports et verrous ;
4. déploiement : Dockerfile, Compose, environnement et dépendances runtime ;
5. documentation : README, conformité et guides ;
6. génération locale : checkpoints, historiques, inférences et exports ;
7. historique/redondance : anciens workflows, caches Python et rendus PDF temporaires.

`requirements.txt` est la dépendance runtime figée de Docker.
`scientific_results/requirements_model.txt` est conservé séparément comme trace
de l'environnement scientifique : il contient notamment `matplotlib` et n'a pas
le même objectif.

Le workflow actif n8n avait le même ID et les mêmes connexions que la copie Git,
mais contenait un A1 numérique plus récent et un rendu Markdown amélioré. Ses
nœuds ont été synchronisés dans le dépôt avant la restructuration.

## Nouvelle organisation

- `backend/` : package FastAPI et agents Python ;
- `models/` : poids finaux, métadonnées et meilleure configuration ;
- `scientific_results/` : résultats et traçabilité Colab en lecture seule ;
- `data/` : MNIST, manifeste et partitions ;
- `n8n/` : workflow définitif, avec sauvegardes dans `n8n/archive/` ;
- `docs/` : guides et conformité ;
- `checkpoints/`, `results/`, `exports/` : artefacts locaux persistants.

Les chemins partagés sont centralisés dans `backend/__init__.py`. Docker démarre
désormais `backend.main:app`. Aucun dossier de couche métier supplémentaire n'a
été créé.

Les caches `.pyc` et les rendus intermédiaires `tmp/pdfs/` ont été supprimés.
Aucun checkpoint, résultat, export, expérience ou volume Docker n'a été supprimé.

## Simplification FastAPI

Nombre initial : 13 endpoints. Nombre final : 9 endpoints.

Endpoints supprimés après recherche dans le code, le workflow, Docker et la
documentation :

- `/a1/validate` : redondant avec A1 JavaScript et les schémas Pydantic de chaque route ;
- `/a3/train` et `/a3/status/{experiment_id}` : ancienne interface Start/Wait/Status non utilisée ;
- `/scientific-results` : sous-ensemble brut de `/a4/evaluate`, sans donnée distincte.

L'ancien registre de jobs et le thread de polling ont été supprimés. Le calcul
PyTorch, les DataLoaders, losses, optimiseurs, métriques, early stopping et
checkpoints sont inchangés. Un verrou simple conserve la protection contre deux
entraînements simultanés.

## Validation réelle

Les 13 scénarios du Manual Trigger n8n ont été exécutés avec succès :

| # | Scénario | Résultat observé |
|---:|---|---|
| 1 | seed `42.5` | refus : entier requis |
| 2 | seed `-42` | refus : hors domaine |
| 3 | dropout `-0.2` | refus : hors `[0,0.5]` |
| 4 | `1.5 epoch` | refus : entier requis |
| 5 | batch `128.5` | refus : entier et domaine autorisé |
| 6 | ratios `70/20/20` | refus : somme différente de 1 |
| 7 | optimiseur Banana | refus explicite |
| 8 | learning rate `0.5` | refus : hors domaine |
| 9 | préparation `70/15/15`, seed 42 | 49 000 / 10 500 / 10 500, split original réutilisé |
| 10 | LeakyReLU, AdamW, 1 époque | entraînement complet réussi |
| 11 | inférence 1609, 22184, 61706 | classes 2, 2, 4; trois prédictions correctes |
| 12 | résultats scientifiques | accuracy 98,238 %, macro-F1 0,982189, aucune réévaluation |
| 13 | export | 63 expériences, CSV + JSON + synthèse |

Résultat réel A3 après restructuration :

- durée : 22,9684 secondes ;
- train : 49 000 images ; validation : 10 500 images ; test utilisé : non ;
- accuracy validation : 0,940857 ; macro-F1 : 0,940398 ;
- loss totale : 0,364886 ; reconstruction : 0,159260 ; classification : 0,205627 ;
- best epoch : 1 ;
- checkpoint : `checkpoints/LOCAL_1796201540111_M9MDD.pt`.

La différence avec une mesure antérieure de 18,67 secondes relève du temps CPU
et de la charge Docker ; toutes les métriques déterministes sont identiques.

Tests API complémentaires réussis : `/`, `/health`, `/a5/experiments`, export,
téléchargement bit-à-bit, validation Pydantic directe, refus de traversée de
chemin et absence réelle des quatre routes supprimées. Backend et n8n ont été
redémarrés sans perte : checkpoint, historique et export ont conservé leur hash.

## Intégrité scientifique

Les SHA-256 des 16 artefacts protégés ont été comparés avant/après déplacement.
Résultat : 16 identiques, 0 différence. Cela inclut :

- `models/final_model.pt` : `d7686c9ef9bd114c51cb2b1de6644e67e4a2cd42d85dd42f8da9eba8cf84471a` ;
- modèle, métadonnées et meilleure configuration ;
- expériences CSV/JSON, métriques finales, rapport de classification ;
- verrous, plan, sélection, versions et exemples d'inférence ;
- `data/splits_seed42.npz` : `e65b81e519578e8eed10088c91199db9429a3a130a193407d3eacbae4d9af085` ;
- manifeste scientifique original.

Aucune expérience existante n'a été supprimée, le modèle final n'a pas été
réentraîné et le test scientifique n'a pas été réévalué.

## État du workflow

- ID : `MNISTLinearSimple01` ;
- nom : `MNIST - Pipeline simple A1 à A5` ;
- 12 nœuds fonctionnels et 5 Sticky Notes ;
- connexions et architecture conservées ;
- A1 corrigé et rendu Markdown actif conservés ;
- cinq URLs internes `http://backend:8000` ;
- aucun LLM, credential externe ou nœud ajouté ;
- aucun champ `top2_class`, `top2_probability` ou `prediction_margin`.
