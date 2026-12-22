# Transaction labeling

Classification de transactions bancaires par catégorie.

## Lancer

```
docker compose up --build
```

Ouvrir http://localhost:8888, aller dans `notebooks/`, créer un notebook.

Dans le notebook, le CSV se charge avec le chemin `../data/transaction-dataset.csv`.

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
  - `title`, en minuscules, sans ponctuation ni espaces, puis découpé en morceaux de 2 et 3 caractères par un TF-IDF ;
  - `merchant_pan_entry_method`, en one-hot ;
  - `amount_value`, en log de la valeur absolue, puis mis à l'échelle.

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

## Avec plus de temps

- **Données en SQL** : le CSV crée des copies éparpillées. Les transactions seraient dans une base SQL alimentée par un pipeline ETL, qui servirait de source unique.
- **Pseudonymisation** : `member_name` et `card_name` sont des données personnelles, inutiles à l'analyse. Elles seraient pseudonymisées ou retirées dès l'ingestion.
- **Validation à l'ingestion** : vérifier automatiquement le schéma, les doublons et les valeurs manquantes à chaque nouvel import.
- **Colonnes non étudiées** : `created_at` (heure, jour), `digitalization_type` et `pfm_recurring_frequency`.
