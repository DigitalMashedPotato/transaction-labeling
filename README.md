# Transaction labeling

Classification de transactions bancaires par catégorie, exposée via une API.

## Approche

- **EDA** : comprendre le dataset et ses défauts (doublons, valeurs manquantes, outliers, variantes de noms, labels bruités).
- **Preprocessing** : ne garder que les variables justifiées par l'EDA, et les transformer pour qu'elles résistent à ces défauts.
- **Modèle** : une baseline TF-IDF + régression logistique, comparée à XGBoost en validation croisée.
- **API** : un endpoint qui reçoit une transaction et renvoie sa `minor_category` et sa `major_category`.

## Lancer

```
docker compose up --build
```

Ouvrir http://localhost:8888 : `notebooks/eda.ipynb` pour l'exploration, `notebooks/preprocessing.ipynb` pour la justification du preprocessing.

## Arrêter

```
docker compose down
```

## EDA : observations

- **Doublons** : 120 transactions apparaissent deux fois, identiques sauf `transaction_id`. Elles sont supprimées.
- **Valeurs manquantes** : `merchant_name` est vide pour 110 retraits DAB, et `title` contient la même information sans aucun manque.
- **Labels** : toutes les transactions ont une `minor_category`. Chaque `minor_category` correspond à une seule `major_category`. Seuls les `refund` n'en ont pas.
- **Refunds** : les 120 `refund` sont exactement les transactions de montant positif.
- **Classes déséquilibrées** : 2341 `supermarkets` contre 118 `hairdresser`.
- **Outliers** : certains montants sont impossibles (jusqu'à -399 180 € chez McDonald's), alors que leur titre et leur label sont cohérents.
- **Noms de marchands** : un même marchand est écrit de plusieurs façons (casse, ponctuation, espaces, numéros de magasin).
- **Labels bruités** : un même marchand peut avoir plusieurs catégories (McDonald's en `transport_means`), sans qu'aucune autre colonne ne l'explique.
- **Mode de saisie** : `merchant_pan_entry_method` dépend fortement de la catégorie (`multimedia` presque toujours `CARD_ON_FILE`, `atm` presque toujours `CHIP`).

## Preprocessing

- Doublons supprimés.
- `refund` : reconnu par une règle (montant positif), puis retiré de l'entraînement. Le modèle traite les 11 autres classes.
- `major_category` : déduite de la `minor_category` prédite, par une table de correspondance.
- Variables :
  - `title`, en minuscules, sans ponctuation ni espaces, puis découpé en morceaux de 2 et 3 caractères par un TF-IDF. Les morceaux de caractères rapprochent les variantes d'un même marchand (`mcdonalds`, `macdonalds`) et reconnaissent un mot porteur de sens dans un titre inconnu (`pharmacie`) ;
  - `merchant_pan_entry_method`, en one-hot ;
  - `amount_value`, en log de la valeur absolue, puis mis à l'échelle. Les outliers sont gardés mais compressés.
- Colonnes écartées : les identifiants (`transaction_id`, `ref_id`, `member_id`, `merchant_id`), les données personnelles (`member_name`, `card_name`) et les colonnes à valeur unique (`amount_currency`, `card_type`).

## Hypothèses

- Le montant est connu dès l'arrivée de la transaction, ce qui n'est pas garanti pour le statut. La règle des refunds utilise donc le signe du montant plutôt que le statut `refunded`, qui donne pourtant le même résultat sur le dataset.
- Chaque `minor_category` appartient à une seule `major_category`. C'est vrai sur ce dataset. Si ça changeait, il faudrait prédire les deux niveaux séparément.
- Les montants aberrants sont des erreurs de montant, pas de catégorie. Les lignes sont gardées.
- Les labels bruités ne sont pas corrigés, faute de pouvoir savoir lequel est le bon. Ils limitent le score maximal atteignable.

## Entraînement

```
docker compose run --rm notebook python -m src.evaluate
docker compose run --rm notebook python -m src.train logistic_regression
```

`evaluate` compare la régression logistique (baseline) et XGBoost en validation croisée à 5 folds, stratifiée par classe, avec deux découpages :

- **grouped** : un même titre reste dans un seul fold, donc le modèle est testé sur des marchands jamais vus ;
- **random** : le modèle est testé sur des marchands déjà vus à l'entraînement.

Les rapports par classe et les matrices de confusion sont dans `reports/`. `train` entraîne le modèle choisi sur toutes les données et le sauvegarde dans `models/`.

Les chemins du dataset et du modèle se changent avec les variables d'environnement `DATA_PATH` et `MODEL_PATH`.

## Résultats

Macro-F1 :

|                       | grouped | random |
| --------------------- | ------- | ------ |
| Régression logistique | 0.552   | 0.900  |
| XGBoost               | 0.565   | 0.906  |

- XGBoost ne fait pas mieux de façon significative. On garde la régression logistique, plus simple et plus rapide.
- L'écart entre les deux découpages montre que le modèle reconnaît bien les marchands connus, mais généralise mal aux marchands nouveaux.
- Les classes les plus faibles sur des marchands nouveaux sont celles dont le nom ne dit rien de la catégorie (`hairdresser`, `others_shopping`, `travel_means`). `pharmacies` tient, parce que le titre contient le mot.
- Limites :
  - des labels bruités (McDonald's en `transport_means`) ;
  - des variantes de titres comme `mcdonalds` et `macdonalds`, qui restent dans des folds différents et rendent le score grouped légèrement optimiste.

## API

```
docker compose run --rm notebook python -m src.train logistic_regression
docker compose up api
```

L'API tourne sur http://localhost:8000. La documentation interactive est sur http://localhost:8000/docs.

```
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"title": "MC DONALD S", "amount_value": -9.5, "merchant_pan_entry_method": "CHIP_CONTACTLESS"}'
```

```json
{ "minor_category": "restaurants", "major_category": "restaurants_bars_cafes" }
```

`GET /health` renvoie le modèle chargé et sa date d'entraînement.

## Tests

```
docker compose run --rm notebook python -m pytest
```

- **e2e** : entraîne un modèle, démarre l'API et vérifie que `/health` renvoie ce modèle.
- **Non-régression** : une transaction évidente par classe doit garder sa catégorie.

Lint et formatage :

```
docker compose run --rm notebook ruff check .
docker compose run --rm notebook ruff format --check .
```

Ces vérifications tournent aussi à chaque pull request, avec GitHub Actions.

## Avec plus de temps

Ce projet est volontairement simple pour tenir dans une demi-journée. Voici ce qui changerait pour une mise en production.

### Données

- **SQL plutôt que CSV** : le CSV crée des copies éparpillées. Les transactions seraient dans une base SQL (BigQuery sur GCP), alimentée par un pipeline ETL, comme source unique pour l'analyse et l'entraînement.
- **Pseudonymisation** : `member_name` et `card_name` sont des données personnelles, inutiles au modèle. Elles seraient pseudonymisées ou retirées dès l'ingestion.
- **Validation à l'ingestion** : schéma, doublons et valeurs manquantes vérifiés automatiquement à chaque import.

### Orchestration

Le pipeline (ingestion, validation, entraînement, évaluation, enregistrement du modèle) serait orchestré par Airflow, avec un réentraînement planifié et des alertes en cas d'échec d'une étape.

### Modèles

- **MLflow** : chaque entraînement serait tracé (paramètres, métriques, rapports), et les modèles versionnés dans un registre. L'API chargerait une version précise, et un retour arrière se ferait en changeant de version. Sur GCP, Vertex AI Model Registry joue le même rôle.
- **Suivi en production** : surveiller la répartition des catégories prédites et la part de titres jamais vus, pour détecter une dérive et déclencher un réentraînement.

### Déploiement

L'API serait déployée sur Cloud Run, privée (`--no-allow-unauthenticated`), avec l'image dans Artifact Registry et le modèle dans Cloud Storage, pour pouvoir le changer sans reconstruire l'image.

### Améliorations du modèle

- **Score de confiance** : renvoyer la probabilité de la classe prédite. En dessous d'un seuil, la transaction serait marquée "à vérifier".
- **Regroupement des marchands** : intégrer un regroupement des titres proches au pipeline, pour réunir `mcdonalds` et `macdonalds`.
- **Labels bruités** : faire relire les marchands qui ont plusieurs catégories, puis réentraîner sur les labels corrigés.
- **Variables non utilisées** : tester `created_at`, `digitalization_type` et `pfm_recurring_frequency`.

### Code

- **Classes abstraites** : le code est écrit en fonctions pour rester court. Dans un projet qui grandit, chaque étape (preprocessing, modèle, prédiction) aurait une classe abstraite comme contrat, avec des implémentations interchangeables.
- **Revue de code** : chaque pull request serait relue et approuvée par un autre développeur avant le merge. Ici, les pull requests ont été fusionnées sans relecture.
- **CI/CD** : la CI (ruff et tests) tourne déjà à chaque pull request. En production, `main` serait protégée (merge seulement si la CI passe et que la revue est approuvée), et un merge sur `main` déclencherait le déploiement sur Cloud Run.
