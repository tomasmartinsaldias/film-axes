# Pipeline offline

## Descarga de IMDb

```
python pipeline/00_download_imdb.py
```

Deja los TSV en `data/raw/imdb/` (no se commitea). Con `--force` los vuelve a bajar. IMDb ofrece estos datos solo para [uso personal y no comercial](https://developer.imdb.com/non-commercial-datasets/): tenerlo en cuenta para el pitch comercial.

## MovieLens

| Qué | De dónde |
| --- | --- |
| `ratings.csv`, `links.csv` | [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) |
| `genome-scores.csv`, `genome-tags.csv`, `links.csv` | [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) (32M no trae el genome) |

Cada versión va en su carpeta (`data/raw/ml-32m/`, `data/raw/ml-25m/`), porque repiten nombres de archivo. Antes de cruzar el genome hay que comparar `movieId → imdbId` entre los dos `links.csv`: que coincidan es un supuesto sin verificar. Revisar también la licencia de cada versión (está en su README) antes del pitch comercial.

**Para desarrollar**, [`ml-latest-small`](https://grouplens.org/datasets/movielens/latest/) (100 mil ratings, 1 MB) tiene `ratings.csv` y `links.csv` y corre en segundos. Sirve para probar que el código funciona e iterar cuando algo falla, **no para sacar números**: GroupLens avisa que no es apto para reportar resultados. No trae genome y la página dice que se actualizó en 9/2018, así que tampoco prueba la cobertura 2019–2023. Como tiene unos 600 usuarios, los umbrales del pipeline (2.000 usuarios hold-out, 80 ratings) tienen que ser parámetros.

## `catalog_base` v0

```
python pipeline/01_ingest_imdb_ml.py
```

Necesita la descarga de IMDb y `data/raw/ml-32m/links.csv`. Deja `data/artifacts/catalog_base.parquet` con las columnas que salen de IMDb y MovieLens; las de TMDB, Wikipedia y `doc_text` se suman después. Al 12/12 son 33.990 películas, 26.382 con `movie_id`. Además de IMDb y MovieLens lee `data/curated/catalog_extra.csv`; las puertas de entrada están en contracts §4.1.

`imdb_z` es el Z-score de `v/(v+m)·R + m/(v+m)·C`, con `m = 5000` y `C` la media del catálogo.

## Pendiente: API key de TMDB

IMDb no trae el idioma original, y hace falta para el cupo de películas no habladas en inglés del Gold Standard. También salen de TMDB `overview`, `keywords`, pósters y proveedores (`catalog_base`, contracts §4.1).

1. Crear una cuenta en [themoviedb.org](https://www.themoviedb.org/) y pedir la key en *Settings → API*.
2. Copiar `.env.example` a `.env` y completar `TMDB_API_KEY`. El `.env` no se commitea.
