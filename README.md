# Homework MNIST - FastAPI, PyTorch et n8n

Pipeline pédagogique à cinq agents pour préparer MNIST, lancer des entraînements
locaux de démonstration, utiliser le modèle final entraîné dans Google Colab et
exporter tous les résultats. Les expériences scientifiques L0 à L7, le tuning,
le modèle final et son test restent gelés et ne sont jamais recalculés au
démarrage.

## Architecture

```text
Chat n8n -> A1 validation -> A2 préparation -> A3 entraînement local
                    |-----> A4 inférence/évaluation -> A5 export
                    |-----> A5 consultation/export
```

- **A1** : Chat Trigger + analyseur JavaScript local, validation déterministe et routage.
- **A2** : MNIST normalisé dans `[0,1]`, partitions stratifiées et test original préservé.
- **A3** : PyTorch CPU, endpoint synchrone simple pour n8n et endpoints asynchrones conservés pour compatibilité.
- **A4** : inférence avec `final_model.pt` ou le checkpoint local produit par A3, et consultation des métriques Colab gelées.
- **A5** : agrégation des 39 expériences scientifiques et des essais locaux, CSV/JSON sans écrasement.

Docker Compose contient seulement `backend` et `n8n`. Dans n8n, les appels
utilisent `http://backend:8000`; depuis le Mac, utilisez `localhost`.

## Démarrage

```bash
cp .env.example .env            # facultatif
docker compose up -d --build
docker compose ps
```

- API : <http://localhost:8000>
- Swagger : <http://localhost:8000/docs>
- n8n : <http://localhost:5678>

Commandes utiles :

```bash
docker compose stop
docker compose restart
docker compose down             # conserve les volumes
docker compose logs -f backend
docker compose logs -f n8n
```

Ne pas utiliser `docker compose down -v`, qui supprimerait le volume n8n de ce
projet. Si un port est occupé, modifiez `BACKEND_PORT` ou `N8N_PORT` dans `.env`.

## Workflow n8n sans clé API

Importez `n8n/MNIST_Simple_Workflow.json` avec **Import from File**. Le workflow
possède un Chat Trigger pour la démonstration et un Manual Trigger qui exécute
les scénarios techniques. Aucune clé API et aucun credential LLM ne sont nécessaires.

- `n8n/MNIST_Simple_Workflow.json` est la nouvelle version pédagogique validée.
- `n8n/MNIST_Workflow.json` est la copie principale de cette version.
- `n8n/MNIST_Workflow_Backup_32_Nodes.json` conserve le précédent workflow détaillé.
- `n8n/MNIST_Workflow_Backup_AI.json` conserve l'ancien workflow AI/OpenAI.

Le nœud **A1 — Analyse et validation** reconnaît l'intention, extrait et valide les
ratios, la seed, l'activation, l'optimiseur, les epochs, le batch size, le
learning rate, la stratégie, le type d'auto-encodeur, la régularisation et les
coefficients de loss avant tout appel FastAPI.

Le workflow est passé de 32 à 17 nœuds au total, soit de 27 à 12 nœuds
fonctionnels hors Sticky Notes. A3 utilise un seul appel synchrone au lieu de la
boucle Start/Wait/Status, sans dupliquer le moteur d'entraînement Python.
La limite technique de 512 images n'est activée que si la demande contient
explicitement « court », « rapide » ou « demo » ; le mot « test » seul conserve
la partition complète. La réponse A5 garde le résultat A3 complet et affiche
également la vraie classe et les dix probabilités de chaque inférence.

Exemples de conversation :

- « Prépare une répartition 70/15/15 avec la seed 42. »
- « Entraîne un modèle Tanh avec Adam pendant 5 epochs. »
- « Prédit les images MNIST 1609, 22184 et 61706. »
- « Affiche les métriques finales. »
- « Exporte toutes les expériences. »

## Endpoints

| Méthode | Endpoint | Agent | Fonction |
|---|---|---|---|
| GET | `/health` | système | Modèle final chargé et état Docker |
| POST | `/a1/validate` | A1 | Validation déterministe des proportions |
| POST | `/a2/prepare` | A2 | Téléchargement/cache MNIST et partitions |
| POST | `/a3/train` | A3 | Démarrage asynchrone d'un entraînement |
| GET | `/a3/status/{experiment_id}` | A3 | Suivi et résultat de l'entraînement |
| POST | `/a3/train-sync` | A3 | Entraînement synchrone utilisé par le workflow simple |
| POST | `/a4/predict` | A4 | Inférence sur des identifiants MNIST |
| GET | `/a4/evaluate` | A4 | Métriques finales Colab, sans réévaluation |
| GET | `/a5/experiments` | A5 | Expériences scientifiques et locales |
| POST | `/a5/export` | A5 | Génération CSV, JSON et synthèse |
| GET | `/a5/download/{filename}` | A5 | Téléchargement d'un export |

### Préparation

```bash
curl -X POST http://localhost:8000/a2/prepare \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"DEMO_PREP","train_ratio":0.7,"validation_ratio":0.15,"test_ratio":0.15,"seed":42,"normalize":true,"stratified":true}'
```

Pour une autre seed/répartition, le ratio test doit rester `0.15` : les indices
du test final original sont gelés. A2 crée alors un nouveau fichier sans écraser
`data/splits_seed42.npz`.

### Entraînement local

```bash
curl -X POST http://localhost:8000/a3/train-sync \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"DEMO_E1","activation":"Tanh","strategy":"joint_training","optimizer":"Adam","ae_type":"standard","reconstruction_loss":"BCE","learning_rate":0.001,"batch_size":128,"max_epochs":1,"patience":7,"min_delta":0.0001,"dropout":0,"weight_decay":0,"lambda_rec":1,"lambda_cls":1,"momentum":0.9,"sparsity_lambda":0.001,"corruption_rate":0.3,"seed":42}'

```

Les checkpoints locaux vont dans `checkpoints/` et les historiques dans
`results/`. Ils portent `execution_type=local_demo_training`, n'utilisent jamais
le test final et ne remettent pas en cause la sélection scientifique Colab.
Les anciens endpoints `/a3/train` et `/a3/status/{experiment_id}` restent disponibles.
Sans `local_demo_max_samples`, une époque parcourt les 49 000 images de la
partition d'entraînement originale et valide sur 10 500 images, sans toucher au
jeu de test.

### Inférence et export

```bash
curl -X POST http://localhost:8000/a4/predict \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"DEMO_INFER","image_ids":[1609,22184,61706],"include_logits":true,"include_reconstruction":true}'

curl -X POST http://localhost:8000/a5/export \
  -H 'Content-Type: application/json' \
  -d '{"export_name":"demo_export","include_inferences":true}'
```

La sortie initiale A4 contient 10 probabilités et 64 valeurs latentes. Les champs
top-2 ne sont volontairement pas encore intégrés : voir `GUIDE_MODIFICATION_LIVE.md`.

## Erreurs courantes

- `INVALID_PARAMETERS` : vérifier bornes, somme des ratios et domaines du PDF.
- `TRAINING_BUSY` : attendre la fin de l'unique entraînement actif.
- `UNKNOWN_EXPERIMENT` : utiliser exactement l'identifiant fourni au démarrage.
- MNIST indisponible : vérifier l'accès réseau du backend au premier appel A2.
- Demande non reconnue : utiliser explicitement préparation, entraînement,
  inférence/prédiction, évaluation/résultats scientifiques ou export.
- Port occupé : vérifier avec `lsof -nP -iTCP:8000 -sTCP:LISTEN` et le port 5678.

Toutes les erreurs API suivent le contrat `status`, `error_code`, `message`,
`agent`, `experiment_id`, `timestamp`.

## Persistance et sécurité

`data/`, `checkpoints/`, `results/` et `exports/` sont des bind mounts. Le volume
`homework_mnist_n8n_data` conserve workflows et credentials. `.env`, MNIST brut,
credentials, caches et artefacts de test lourds sont exclus de Git. Le backend
vérifie le SHA-256 du modèle final à chaque démarrage.

