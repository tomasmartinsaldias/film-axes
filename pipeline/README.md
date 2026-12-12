# Pipeline offline

## Descarga de IMDb

```
python pipeline/00_download_imdb.py
```

Deja los TSV en `data/raw/imdb/` (no se commitea). Con `--force` los vuelve a bajar. IMDb ofrece estos datos solo para [uso personal y no comercial](https://developer.imdb.com/non-commercial-datasets/): tenerlo en cuenta para el pitch comercial.

## Pendiente: API key de TMDB

IMDb no trae el idioma original, y hace falta para el cupo de películas no habladas en inglés del Gold Standard. También salen de TMDB `overview`, `keywords`, pósters y proveedores (`catalog_base`, contracts §4.1).

1. Crear una cuenta en [themoviedb.org](https://www.themoviedb.org/) y pedir la key en *Settings → API*.
2. Copiar `.env.example` a `.env` y completar `TMDB_API_KEY`. El `.env` no se commitea.

## Pendiente: `title.principals`

El script no baja `title.principals.tsv.gz` (~795 MB). Hace falta para compositores y elenco (`cast_size`, contracts §4.1): sumarlo a `FILES` al escribir `01_ingest_imdb_ml.py`.
