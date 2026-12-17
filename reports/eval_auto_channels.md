# Evaluación automática de canales (búsqueda por reseña y recuperación de tags)

Semilla 17. Pool: películas con >= 5000 votos. DATA_DIR: `C:\dev\austral\film-axes\data\artifacts`. Tiempo total: 119.9 s.

## Eval 1 - búsqueda de ítem conocido desde el texto de una reseña

n = 600 reseñas (una por película), pool = 19768 películas (azar: hit@10 = 0.001). Pre-2000: 43, 2000+: 557. Filtros (reseñas vistas = 1780): fuera del pool 79, largo fuera de 15-60 palabras 430, nombra título/director/reparto 645, demasiado evaluativa (>= 2 palabras de opinión) 26.

Tono con leave-one-out: la película objetivo tiene vector de tono (cnt-1 >= 3) en 0.997 de los casos; sin vector, el canal no la rankea (cuenta como fallo).

### Canales solos

| canal | hit@1 | hit@10 | hit@50 | MRR | MRR pre-2000 | MRR 2000+ |
|---|---|---|---|---|---|---|
| plot_doc | 0.013 | 0.058 | 0.095 | 0.029 | 0.048 | 0.027 |
| plot_alt | 0.018 | 0.035 | 0.072 | 0.025 | 0.025 | 0.025 |
| lexical | 0.023 | 0.063 | 0.138 | 0.038 | 0.029 | 0.039 |
| tone | 0.062 | 0.148 | 0.267 | 0.095 | 0.029 | 0.100 |

### Fusión RRF ponderada, trama = plot_doc (5 mejores por MRR de 26)

| pesos | hit@1 | hit@10 | hit@50 | MRR | MRR pre-2000 | MRR 2000+ |
|---|---|---|---|---|---|---|
| plot=0 lexical=0.5 tone=0.5 | 0.075 | 0.202 | 0.272 | 0.119 | 0.046 | 0.124 |
| plot=0 lexical=1 tone=1 | 0.075 | 0.202 | 0.272 | 0.119 | 0.046 | 0.124 |
| plot=0.5 lexical=1 tone=1 | 0.077 | 0.195 | 0.277 | 0.118 | 0.052 | 0.123 |
| plot=0 lexical=0.5 tone=1 | 0.075 | 0.183 | 0.292 | 0.115 | 0.062 | 0.119 |
| plot=0.5 lexical=0.5 tone=0.5 | 0.070 | 0.177 | 0.273 | 0.108 | 0.069 | 0.111 |
| (pesos iguales, referencia) | 0.070 | 0.177 | 0.273 | 0.108 | 0.069 | 0.111 |

### Fusión RRF ponderada, trama = plot_alt (5 mejores por MRR de 26)

| pesos | hit@1 | hit@10 | hit@50 | MRR | MRR pre-2000 | MRR 2000+ |
|---|---|---|---|---|---|---|
| plot=0 lexical=0.5 tone=0.5 | 0.075 | 0.202 | 0.272 | 0.119 | 0.046 | 0.124 |
| plot=0 lexical=1 tone=1 | 0.075 | 0.202 | 0.272 | 0.119 | 0.046 | 0.124 |
| plot=0.5 lexical=1 tone=1 | 0.070 | 0.197 | 0.273 | 0.115 | 0.051 | 0.120 |
| plot=0 lexical=0.5 tone=1 | 0.075 | 0.183 | 0.292 | 0.115 | 0.062 | 0.119 |
| plot=0.5 lexical=0.5 tone=1 | 0.070 | 0.193 | 0.305 | 0.111 | 0.063 | 0.114 |
| (pesos iguales, referencia) | 0.063 | 0.185 | 0.272 | 0.105 | 0.055 | 0.109 |

## Eval 2 - recuperación de tags desde su nombre

n = 200 tags de tipo tema (>= 30 películas reales con valor >= 0,5, sin tags de recepción). Candidatas: 11290 películas con genome real y >= 5000 votos. Verdad = top 30 por valor real de genome. Solo canales de texto; `oracle_themes` es el canal de temas sobre la misma fuente que la verdad (cota superior trivial, no una evaluación).

**Fuga.** `doc_minilm` incluye los 12 tags de genome principales de cada película y `lexical` las keywords de TMDB. En la verdad: el tag está en el top-12 de la película en 0.808 de los casos y en sus keywords TMDB en 0.256. Por eso se reporta también la variante **sin fuga**: se sacan del pool las películas que tienen el tag en su top-12 (el 0.011 del pool por tag, en promedio) y la verdad se arma con el resto (el top 30 de las películas restantes: son verdades de valor algo menor, por eso no son comparables en absoluto con la variante con fuga, solo entre canales). `plot_alt` (plot_minilm) no tiene fuga de tags; `lexical` conserva la fuga por keywords. Tono no tiene fuga.

### consulta = nombre del tag; con fuga (todo el pool)

| canal | precision@10 | nDCG@30 | MRR |
|---|---|---|---|
| plot_doc | 0.147 | 0.120 | 0.295 |
| plot_alt | 0.100 | 0.081 | 0.225 |
| lexical | 0.223 | 0.194 | 0.381 |
| tone | 0.164 | 0.130 | 0.395 |
| oracle_themes | 1.000 | 0.999 | 1.000 |
| fusión (plot_doc) plot=0.5 lexical=1 tone=0.5 | 0.308 | 0.245 | 0.493 |
| fusión (plot_doc) plot=0 lexical=1 tone=0.5 | 0.282 | 0.232 | 0.496 |
| fusión (plot_alt) plot=0.5 lexical=1 tone=0.5 | 0.291 | 0.238 | 0.503 |
| fusión (plot_alt) plot=0 lexical=1 tone=0.5 | 0.282 | 0.232 | 0.496 |

### consulta = nombre del tag; sin fuga de top-12

| canal | precision@10 | nDCG@30 | MRR |
|---|---|---|---|
| plot_doc | 0.055 | 0.051 | 0.149 |
| plot_alt | 0.039 | 0.032 | 0.097 |
| lexical | 0.103 | 0.086 | 0.232 |
| tone | 0.076 | 0.059 | 0.228 |
| oracle_themes | 1.000 | 1.000 | 1.000 |
| fusión (plot_doc) plot=0.5 lexical=1 tone=0.5 | 0.139 | 0.114 | 0.314 |
| fusión (plot_doc) plot=0.5 lexical=1 tone=1 | 0.121 | 0.106 | 0.321 |
| fusión (plot_alt) plot=0.5 lexical=1 tone=0.5 | 0.126 | 0.105 | 0.293 |
| fusión (plot_alt) plot=0 lexical=1 tone=0.5 | 0.122 | 0.104 | 0.269 |

### consulta = "a film about <tag>"; con fuga (todo el pool)

| canal | precision@10 | nDCG@30 | MRR |
|---|---|---|---|
| plot_doc | 0.129 | 0.105 | 0.287 |
| plot_alt | 0.068 | 0.054 | 0.173 |
| lexical | 0.223 | 0.194 | 0.381 |
| tone | 0.154 | 0.125 | 0.410 |
| oracle_themes | 1.000 | 0.999 | 1.000 |
| fusión (plot_doc) plot=0.5 lexical=1 tone=0.5 | 0.303 | 0.245 | 0.528 |
| fusión (plot_doc) plot=0 lexical=1 tone=0.5 | 0.284 | 0.238 | 0.531 |
| fusión (plot_alt) plot=0 lexical=1 tone=0.5 | 0.284 | 0.238 | 0.531 |
| fusión (plot_alt) plot=0.5 lexical=1 tone=0.5 | 0.291 | 0.237 | 0.520 |

### consulta = "a film about <tag>"; sin fuga de top-12

| canal | precision@10 | nDCG@30 | MRR |
|---|---|---|---|
| plot_doc | 0.048 | 0.043 | 0.154 |
| plot_alt | 0.022 | 0.021 | 0.085 |
| lexical | 0.103 | 0.086 | 0.232 |
| tone | 0.066 | 0.056 | 0.209 |
| oracle_themes | 1.000 | 1.000 | 1.000 |
| fusión (plot_doc) plot=0.5 lexical=1 tone=0.5 | 0.135 | 0.110 | 0.294 |
| fusión (plot_doc) plot=0 lexical=1 tone=0.5 | 0.123 | 0.107 | 0.297 |
| fusión (plot_alt) plot=0 lexical=1 tone=0.5 | 0.123 | 0.107 | 0.297 |
| fusión (plot_alt) plot=0.5 lexical=1 tone=0.5 | 0.126 | 0.106 | 0.298 |

## Pesos recomendados

Regla: mayor MRR en la eval 1 con nDCG@30 de la eval 2 (sin fuga, consulta = nombre del tag) de al menos 95% del mejor canal de texto solo (0.086).

**Recomendado: trama = plot_doc, plot=0 lexical=0.5 tone=0.5** (eval 1: hit@10 0.202, MRR 0.119; eval 2: nDCG@30 0.101, MRR 0.300).

Cinco mejores por MRR de la eval 1:

| trama | pesos | eval1 hit@10 | eval1 MRR | eval2 nDCG@30 | eval2 MRR |
|---|---|---|---|---|---|
| plot_doc | plot=0 lexical=0.5 tone=0.5 | 0.202 | 0.119 | 0.101 | 0.300 |
| plot_doc | plot=0 lexical=1 tone=1 | 0.202 | 0.119 | 0.101 | 0.300 |
| plot_alt | plot=0 lexical=0.5 tone=0.5 | 0.202 | 0.119 | 0.101 | 0.300 |
| plot_alt | plot=0 lexical=1 tone=1 | 0.202 | 0.119 | 0.101 | 0.300 |
| plot_doc | plot=0.5 lexical=1 tone=1 | 0.195 | 0.118 | 0.106 | 0.321 |

## Advertencias

- Las reseñas de la eval 1 son texto de críticos; el canal de tono se construye con reseñas de críticos, así que le favorece la similitud de género textual (aun con leave-one-out). No se compara bien contra trama/léxico en términos absolutos.
- Se descartan reseñas que nombran título, director o reparto (nombre completo o apellido de >= 4 letras): los títulos de una palabra común (p. ej. pronombres) quedan sub-muestreados. El filtro de reseñas evaluativas es una heurística de lista de palabras.
- El léxico (TF-IDF sobre título, overview, keywords) y doc_minilm contienen el overview de la película, y las reseñas de críticos suelen parafrasearlo: la eval 1 mide búsqueda por descripción, no por tema.
- Eval 2: la verdad sale del genome (valores reales de MovieLens, opiniones de usuarios con sesgo de popularidad); las candidatas están limitadas a películas con genome real y >= 5000 votos. `doc_minilm` y `lexical` están contaminados (ver Fuga); la variante sin fuga cubre doc_minilm pero no las keywords TMDB.
- El oracle de temas es trivial (misma fuente que la verdad) y solo sirve de referencia de techo.
- La elección de pesos sale de 600 y 200 casos con semilla fija; las diferencias de unos pocos puntos están dentro del ruido (n de 600: error estándar de hit@10 cercano a 0,02). La eval 1 tiene pocas películas anteriores a 2000 (las reseñas de críticos son sobre todo modernas): el corte por década es indicativo.
