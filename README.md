# tars

Recomendador de playlists por conteúdo usando o dataset `devdope/900k-spotify`.

```powershell
pip install -r requirements.txt
python recommender.py train --limit 10000
python recommender.py recommend "Even When the Waters Cold"
python recommender.py recommend "sadness hip hop running"
```

O treino baixa o dataset uma vez pelo KaggleHub, lê no máximo 10.000 músicas por padrão e grava `model.joblib`. O limite máximo é 25.000.
