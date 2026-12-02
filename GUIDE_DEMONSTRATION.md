# Guide de démonstration vidéo - 10 minutes

## 0:00 à 1:00 - Contexte et architecture

Présenter les cinq agents et distinguer clairement :

- les expériences scientifiques L0-L7, tuning, entraînement final et test réalisés dans Colab ;
- les essais locaux n8n, uniquement démonstratifs et évalués sur validation ;
- le modèle final gelé utilisé par A4.

Montrer `docker compose ps`, puis Swagger et n8n.

## 1:00 à 2:30 - A1 et A2

Dans le chat n8n : « Prépare une répartition 70/15/15 avec la seed 42. »
Montrer le JSON validé, les tailles 49 000/10 500/10 500, la stratification,
l'absence de chevauchement et `reused_original_splits=true`.

Montrer qu'A1 est un nœud Code JavaScript local : la démonstration ne dépend
d'aucun compte externe, credential ou accès à un modèle de langage.

Montrer rapidement qu'une somme invalide produit `INVALID_PARAMETERS`.

## 2:30 à 4:30 - A3

Demander un entraînement Tanh/Adam d'une epoch pour la démonstration. L'identifiant
`LOCAL_...` est généré automatiquement et la référence de partitions retournée
par A2 est transmise directement à A3. Montrer :

- le retour asynchrone et la boucle Wait + statut ;
- la sortie séparée en cas d'échec, d'interruption ou après 60 suivis ;
- les losses reconstruction/classification/totale ;
- accuracy, macro-F1, métriques par classe et norme du gradient ;
- checkpoint, historique, meilleur epoch, durée et `test_set_used=false`.

Ne jamais présenter cet essai court comme une nouvelle conclusion scientifique.

## 4:30 à 5:30 - Résultats scientifiques

Appeler `/a4/evaluate`. Montrer `recomputed=false`, la provenance Colab, accuracy
`0.9823809523809524` et macro-F1 `0.9821892040708547`.

## 5:30 à 7:00 - A4 avant modification

Exécuter exactement les images `1609`, `22184`, `61706`. Vérifier pour chacune :

- classe réelle et prédite ;
- 10 probabilités dont la somme est proche de 1 ;
- confiance = maximum ;
- 64 valeurs latentes et reconstruction de 784 valeurs ;
- absence des champs top-2.

Conserver ces trois identifiants pour la séquence continue suivante.

## 7:00 à 8:30 - Modification commune en direct

Suivre `GUIDE_MODIFICATION_LIVE.md` sans coupure : JSON initial, fichier A4,
bloc ajouté, fichier A5, réexécution des mêmes images, nouveau JSON et trois
soustractions numériques.

## 8:30 à 9:30 - A5

Déclencher l'export. Montrer CSV, JSON, synthèse, 39 expériences scientifiques,
essais locaux séparés, inférences et fichiers manquants signalés sans invention.

## 9:30 à 10:00 - Conclusion

Résumer reproductibilité, absence de data leakage, persistance Docker et limites.
Le visage doit rester visible et la vidéo doit durer entre 9 et 11 minutes.

## Commandes de secours

```bash
docker compose up -d --build
docker compose restart
docker compose logs --tail=100 backend n8n
curl http://localhost:8000/health
```

