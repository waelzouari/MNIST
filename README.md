# Homework MNIST — FastAPI, PyTorch et n8n

Projet pédagogique à cinq agents pour préparer MNIST, entraîner localement un
auto-encodeur/classifieur, utiliser le modèle scientifique final produit dans
Google Colab et exporter les résultats. Les expériences Colab, le modèle final
et l'évaluation du test sont gelés : Docker ne les recalcule jamais.

## Architecture

```text
Chat n8n → A1 validation JS → A2 préparation → A3 entraînement local
                         ├──→ A4 inférence/évaluation → A5 export
                         └──→ A5 consultation/export
```

- **A1** analyse et valide la conversation dans un nœud Code JavaScript, sans LLM.
- **A2** charge MNIST dans `[0,1]` et protège les partitions scientifiques.
- **A3** exécute un entraînement PyTorch CPU synchrone sur train/validation.
- **A4** utilise le modèle Colab final ou un checkpoint local et lit les métriques gelées.
- **A5** agrège expériences scientifiques et locales, puis produit CSV/JSON.

## Arborescence

```text
backend/               API et agents Python A2 à A5
models/                modèle final, métadonnées et meilleure configuration
scientific_results/    résultats, verrous et traçabilité Colab en lecture seule
data/                  cache MNIST, manifeste et partitions originales
n8n/                   workflow définitif; anciennes versions dans archive/
docs/                  conformité et guides de démonstration
checkpoints/            poids produits uniquement par les entraînements locaux
results/                historiques et inférences locales
exports/                exports A5 générés
```

Rôle des modules du backend :

- `backend/main.py` : application FastAPI, chargement sécurisé et erreurs normalisées.
- `backend/schemas.py` : contrats Pydantic et validation backend.
- `backend/models.py` : architectures PyTorch finale et configurable.
- `backend/data_preparation.py` : chargement, normalisation et partitions MNIST.
- `backend/training.py` : entraînement local, métriques et checkpoints.
- `backend/inference.py` : inférence et lecture de l'évaluation Colab.
- `backend/export.py` : registre consolidé et exports.
- `backend/__init__.py` : chemins partagés, définis en un seul endroit.

`scientific_results/requirements_model.txt` documente l'environnement de travail
scientifique/Colab. `requirements.txt`, figé, est la seule liste installée par
Docker pour l'application.

## Démarrage Docker

```bash
cp .env.example .env            # facultatif
docker compose up -d --build
docker compose ps
```

- API : <http://localhost:8000>
- Swagger : <http://localhost:8000/docs>
- n8n : <http://localhost:5678>

```bash
docker compose stop
docker compose restart
docker compose down             # conserve les volumes
docker compose logs -f backend
docker compose logs -f n8n
```

Ne jamais utiliser `docker compose down -v` : le volume nommé
`homework_mnist_n8n_data` contient les workflows et credentials n8n. Les ports
sont publiés uniquement sur localhost et peuvent être adaptés dans `.env`.

## Workflow n8n

Importer `n8n/MNIST_Workflow.json` ou sa copie identique
`n8n/MNIST_Simple_Workflow.json`. Son ID reste `MNISTLinearSimple01` et son nom
`MNIST - Pipeline simple A1 à A5`.

Le workflow contient 12 nœuds fonctionnels et 5 Sticky Notes, sans LLM ni clé
API. Il conserve Chat Trigger, Manual Trigger, Switch, les cinq agents, les
validations numériques A1 et le rendu Markdown des probabilités. Le Manual
Trigger contient les 13 scénarios de non-régression. Les anciens workflows sont
conservés uniquement pour traçabilité dans `n8n/archive/` et ne sont plus
compatibles avec l'API simplifiée.

Exemples :

- « Prépare MNIST avec une répartition 70/15/15 et seed 42. »
- « Entraîne MNIST avec LeakyReLU, AdamW, 1 epoch et batch size 128. »
- « Prédit les images 1609, 22184 et 61706. »
- « Affiche les résultats scientifiques. »
- « Exporte toutes les expériences. »

Les mots « court », « rapide » ou « demo » activent explicitement la limite
technique de 512 images. Sans cette option, une époque utilise 49 000 images
train et 10 500 images validation. Le jeu de test n'est jamais utilisé par A3.

## API simplifiée — 9 endpoints

| Méthode | Endpoint | Rôle |
|---|---|---|
| GET | `/` | Informations système |
| GET | `/health` | Santé et modèle final chargé |
| POST | `/a2/prepare` | Préparation reproductible de MNIST |
| POST | `/a3/train-sync` | Entraînement PyTorch local synchrone |
| POST | `/a4/predict` | Inférence modèle final ou checkpoint local |
| GET | `/a4/evaluate` | Lecture des métriques Colab, sans réévaluation |
| GET | `/a5/experiments` | Expériences scientifiques et locales |
| POST | `/a5/export` | Génération CSV, JSON et synthèse |
| GET | `/a5/download/{filename}` | Téléchargement sécurisé d'un export |

Les schémas Pydantic restent actifs sur tous les appels directs. Les erreurs
suivent le contrat `status`, `error_code`, `message`, `agent`, `experiment_id`,
`timestamp`.

## Appels directs

```bash
curl -X POST http://localhost:8000/a2/prepare \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"DEMO_PREP","train_ratio":0.7,"validation_ratio":0.15,"test_ratio":0.15,"seed":42,"normalize":true,"stratified":true}'

curl -X POST http://localhost:8000/a3/train-sync \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"DEMO_E1","partitions_file":"data/splits_seed42.npz","activation":"Tanh","strategy":"joint_training","optimizer":"Adam","ae_type":"standard","reconstruction_loss":"BCE","learning_rate":0.001,"batch_size":128,"max_epochs":1,"patience":7,"min_delta":0.0001,"dropout":0,"weight_decay":0,"lambda_rec":1,"lambda_cls":1,"momentum":0.9,"sparsity_lambda":0.001,"corruption_rate":0.3,"seed":42}'

curl -X POST http://localhost:8000/a4/predict \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"DEMO_INFER","image_ids":[1609,22184,61706],"include_logits":true,"include_reconstruction":true}'

curl -X POST http://localhost:8000/a5/export \
  -H 'Content-Type: application/json' \
  -d '{"export_name":"demo_export","include_inferences":true}'
```

Le ratio test doit rester `0.15`. A2 ne remplace jamais
`data/splits_seed42.npz`. Les sorties locales sont persistantes dans
`checkpoints/`, `results/` et `exports/` et sont séparées des résultats Colab.

## Reproductibilité et sécurité scientifique

Au démarrage, le backend vérifie le SHA-256 de `models/final_model.pt` contre
ses métadonnées. A4 renvoie `recomputed=false` pour l'évaluation scientifique.
Les fichiers sous `scientific_results/` ne sont jamais écrits par l'application.

La sortie A4 contient la vraie classe, la prédiction, dix probabilités,
la seconde classe la plus probable (`top2_class`, `top2_probability`), la marge
Top-1/Top-2 (`prediction_margin`), 64 valeurs latentes et éventuellement la
reconstruction. A5 conserve ces champs dans la synthèse d'export lorsque le
résultat d'inférence est transmis. La modification filmée est documentée dans
`docs/GUIDE_MODIFICATION_LIVE.md`.

Les commandes et résultats attendus pour la présentation sont détaillés dans
`docs/GUIDE_DEMONSTRATION.md` et la conformité dans
`docs/CONFORMITE_CAHIER_DES_CHARGES.md`.
