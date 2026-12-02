# Conformité au cahier des charges

| Exigence | État | Fichiers | Preuve disponible |
|---|---|---|---|
| Architecture 784-256-64-256-784, tête 64-10 | Réalisé | `backend/models.py` | modèle final chargé, 436 186 paramètres |
| A1 conversation et validation déterministe | Réalisé sans clé API | workflow, `backend/schemas.py` | treize scénarios intégrés; paramètres numériques invalides refusés explicitement |
| A2 MNIST `[0,1]`, stratifié, reproductible | Réalisé | `backend/data_preparation.py` | partitions originales protégées, chevauchement nul |
| Indépendance du test final | Réalisé | A2/A3 | indices test originaux identiques, A3 indique `test_set_used=false` |
| A3 entraînement PyTorch réel | Réalisé | `backend/training.py`, `backend/models.py`, `/a3/train-sync` | une époque sur 49 000 train + 10 500 validation; rétropropagation, optimiseur et checkpoint réels |
| Optimiseurs et activations autorisés | Réalisé | schémas, modèles, training | validation des domaines et construction configurable |
| Standard/Sparse/Denoising, S1/S2 | Réalisé | `backend/training.py` | pénalité sparse, corruption DAE, pré-entraînement puis fine-tuning |
| Early stopping et meilleur checkpoint | Réalisé | `backend/training.py` | patience 7, min delta 1e-4, restauration des poids |
| A4 inférence réelle | Réalisé | `backend/inference.py` | modèle final et checkpoint local; 3 images, 10 probabilités, latent 64, reconstruction 784 |
| Évaluation finale une seule fois | Réalisé | A4 | métriques lues avec provenance Colab, `recomputed=false` |
| A5 agrégation/export | Réalisé | `backend/export.py` | CSV/JSON/synthèse, originaux non modifiés |
| Erreurs normalisées section 14.5 | Réalisé | `backend/main.py` | `INVALID_PARAMETERS`, A2 et A3 normalisés |
| Workflow importable avec cinq agents | Réalisé | `MNIST_Simple_Workflow.json` | import n8n 2.39.5 réussi; 12 nœuds fonctionnels et cinq Sticky Notes |
| Workflow déclenche un entraînement | Réalisé | workflow JSON | A1, A2, A3 sync, A4 checkpoint local et A5 exécutés jusqu'au succès |
| Conservation du contexte A3 | Réalisé | contrats A4/A5 et réponse finale | losses, accuracy, macro-F1, durée, best epoch et checkpoint conservés après inférence/export |
| Arrêt sur erreur backend | Réalisé | sorties d'erreur HTTP | 60/20/20 accepté par A1 puis refusé par A2; A3 non déclenché |
| Docker Compose à deux services | Réalisé | Compose/Dockerfile | backend healthy, n8n accessible |
| Modification top-2 en direct | Préparée, volontairement non appliquée | guide live | doit être réalisée sans coupure dans la vidéo |
| Rapport PDF 5 pages + annexes | À produire par l'étudiant | hors dépôt actuel | livrable personnel |
| Notebook Colab principal | À joindre par l'étudiant | absent du projet | livrable scientifique personnel |
| Vidéo 10 min ±1, visage visible | À enregistrer par l'étudiant | guide démonstration | livrable personnel |
| Journal 5 à 8 événements et déclaration IA | À rédiger par l'étudiant | absent | observations personnelles obligatoires |

Les expériences techniques locales portent le préfixe `TECH_` et ne constituent
pas des résultats scientifiques. Les checksums du modèle final et des partitions
originales sont contrôlés avant et après les tests.
