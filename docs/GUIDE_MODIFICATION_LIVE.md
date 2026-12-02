# Modification commune A4/A5 à réaliser en direct

Ne pas appliquer ce guide avant la séquence vidéo. Aucun réentraînement n'est nécessaire.

## 1. Sortie initiale

Dans Swagger ou n8n, exécuter A4 avec les images `1609`, `22184`, `61706` et
montrer que chaque résultat contient `predicted_class`, `confidence` et
`probabilities`, mais pas les trois champs top-2.

## 2. Modifier A4

Ouvrir `backend/inference.py`. Dans `predict`, juste après :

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

Ouvrir `backend/export.py`. Après la création du fichier JSON, créer aussi un CSV des
inférences du nouvel export :

```python
inferences_csv = EXPORTS_DIR / f"{request.export_name}_inferences.csv"
pd.json_normalize(payload.get("inferences", [])).to_csv(inferences_csv, index=False)
```

Ajouter ensuite `str(inferences_csv)` à la liste `files` retournée. Cette
modification prouve que l'agent A5 propage la nouvelle interface sans exiger que
les anciennes inférences, créées avant la vidéo, possèdent déjà ces champs. Elle
ne change aucune métrique scientifique.

## 4. Reconstruire et réexécuter

```bash
docker compose up -d --build backend
```

Réexécuter exactement `1609`, `22184`, `61706` avec l'identifiant
`LIVE_TOP2`, puis lancer A5 avec un nouveau nom d'export. Ne supprimez aucun
fichier scientifique. Vérifier que les trois nouvelles lignes sont présentes
dans le JSON et dans le CSV, avec les trois nouvelles colonnes.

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

