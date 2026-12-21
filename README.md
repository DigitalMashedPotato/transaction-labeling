# Transaction labeling

Setup Docker : Jupyter Notebook avec pandas, scikit-learn, matplotlib et FastAPI.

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
