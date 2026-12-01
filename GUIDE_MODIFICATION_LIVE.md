# Modification commune A4/A5 à réaliser en direct

Ne pas appliquer ce guide avant la séquence vidéo. Aucun réentraînement n'est nécessaire.

## 1. Sortie initiale

Dans Swagger ou n8n, exécuter A4 avec les images `1609`, `22184`, `61706` et
montrer que chaque résultat contient `predicted_class`, `confidence` et
`probabilities`, mais pas les trois champs top-2.

## 2. Modifier A4

Ouvrir `inference.py`. Dans `predict`, juste après :

```python
predicted = int(probabilities.argmax().item())
```

ajouter :

```python
top_values, top_indices = torch.topk(probabilities, k=2)
top2_class = int(top_indices[1].item())
top2_probability = float(top_values[1].item())
prediction_margin = float(top_values[0].item() - top_values[1].item())
```

Puis, dans le dictionnaire `item`, après `confidence`, ajouter :

```python
"top2_class": top2_class,
"top2_probability": top2_probability,
"prediction_margin": prediction_margin,
```

## 3. Modifier A5

Ouvrir `export.py`. Dans `export_results`, après le chargement des inférences,
ajouter une validation explicite avant l'écriture du JSON :

```python
for inference in payload.get("inferences", []):
    required = {"top2_class", "top2_probability", "prediction_margin"}
    if not required.issubset(inference):
        raise ValueError("Les champs top-2 sont absents d'une inférence.")
```

Cette modification prouve que l'agent d'export connaît et contrôle la nouvelle
interface. Elle ne change aucune métrique scientifique.

## 4. Reconstruire et réexécuter

```bash
docker compose up -d --build backend
```

Supprimer uniquement le fichier d'inférences local si vous voulez un export ne
contenant que la nouvelle structure, ou choisir un nouveau nom d'export. Ne
supprimez aucun fichier scientifique.

Réexécuter exactement `1609`, `22184`, `61706`, puis A5 export.

## 5. Vérification numérique

Pour chacune des trois images :

1. trier mentalement ou avec le JSON les 10 probabilités ;
2. vérifier `predicted_class = argmax(probabilities)` ;
3. vérifier que `top2_class` est le second indice ;
4. calculer `confidence - top2_probability` ;
5. comparer le résultat à `prediction_margin` avec une petite tolérance flottante.

Commande facultative après la modification :

```bash
curl -s -X POST http://localhost:8000/a4/predict \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"LIVE_TOP2","image_ids":[1609,22184,61706]}' \
  | python3 -m json.tool
```

Capturer le JSON avant et après pour le rapport. Expliquer que la marge mesure
l'écart de confiance entre les deux classes les plus probables.

