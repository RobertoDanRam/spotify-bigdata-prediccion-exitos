# Predicción de éxito comercial en Spotify (45M de canciones)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square)
![Polars](https://img.shields.io/badge/Polars-Streaming-CD792C?style=flat-square)
![Apache Parquet](https://img.shields.io/badge/Parquet-Hive%20Partitioned-50ABF1?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-HistGradientBoosting-F7931E?style=flat-square)

Pipeline de ingeniería de datos y aprendizaje supervisado construido sobre un catálogo de **45.05 millones de canciones de Spotify** para responder una pregunta concreta de negocio:

> ¿Es posible predecir, antes de su lanzamiento, si una canción entrará al Top 5% de popularidad comercial en Spotify usando únicamente sus características acústicas, duración, formato y género principal?

**Respuesta corta:** sí como filtro de priorización para equipos A&R, no como predictor individual de viralidad. Validado estrictamente sobre lanzamientos futuros (`2024–2026`) y sin fuga de datos, `HistGradientBoosting` multiplica por **4.08x** la probabilidad de identificar éxitos dentro del Top 5% mejor puntuado (`19.71%` de precisión frente a `4.83%` al azar), capturando el `20.4%` de todos los hits futuros revisando apenas el `5%` del volumen entrante.

---

## Resultados en datos futuros (2024–2026)

El conjunto de prueba representa lanzamientos posteriores al periodo de entrenamiento (`13.09M` de registros totales en `2024–2026`, evaluados sobre una muestra determinística de `~501k` canciones tras entrenar en `~1M` del periodo `1900–2023`). Debido al desbalance severo de clases (`~5%` positivos), la evaluación principal se centró en `PR-AUC` y en métricas de ranking operativo (`Precision@5%` y `Lift@5%`).

| Modelo | ROC-AUC | PR-AUC | Precision@5% | Lift@5% |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (azar estratificado) | 0.5000 | 0.0483 | 4.83% | 1.00x |
| Regresión Logística | 0.7555 | 0.1368 | ~18.8% | 3.89x |
| **HistGradientBoosting** | **0.7667** | **0.1448** | **19.71%** | **4.08x** |

### Impacto operativo estimado (escenario A&R)

Suponiendo un sello o distribuidora que recibe **1,000 demos al mes** y solo tiene presupuesto de promoción o tiempo de revisión humana para impulsar el **Top 5% (50 canciones)**:

- **Selección al azar:** ~2.4 éxitos reales (`4.83%` de acierto).
- **Priorización con HistGradientBoosting:** ~9.9 éxitos reales (`19.71%` de acierto).
- **Ganancia neta:** **4.08x** más hits detectados con el mismo presupuesto operativo.

---

## Arquitectura e ingeniería de datos

El procesamiento completo se ejecutó en local utilizando **Polars en modo Lazy y Streaming**, evitando saturar la memoria RAM al trabajar con decenas de millones de filas y aplicando *downcasting* numérico (`Float32`, `Int16`, `Int8`).

### Auditoría y limpieza

De los **45,059,660 registros originales**, se descartó únicamente el **0.2511%** (`113,149` filas) por inconsistencias físicas o temporales, conservando **44,946,511 canciones limpias** (`99.75%`).

| Regla de descarte | Registros eliminados | % del total | Motivo |
| :--- | :---: | :---: | :--- |
| `loudness` fuera de `[-60, 0]` dBFS | 77,566 | 0.1721% | Imposibilidad física en audio digital |
| Duración inválida (`<= 0` o extrema) | 18,043 | 0.0400% | Pistas vacías o errores de codificación |
| `tempo <= 0` BPM | 13,922 | 0.0309% | Silencios o pistas sin pulso detectable |
| `release_year` fuera de rango | 3,613 | 0.0080% | Fechas corruptas en metadatos |
| Nulos en campos críticos | 5 | 0.00001% | Registros incompletos |

### Almacenamiento y rendimiento

Los datos limpios se escribieron en **Apache Parquet particionado estilo Hive** dividido en 5 bloques temporales (`~5.41 GB` totales en disco). En pruebas de lectura sobre la partición `2024–2026` (`13.09M` de filas), el motor ejecutó la consulta en **0.058 segundos** mediante *Partition Pruning* (leyendo 1 de 5 particiones) y proyección de columnas.

---

## Hallazgos principales del análisis exploratorio

1. **Cola larga extrema:** el `72.53%` del catálogo tiene una popularidad menor a `0.10`. El corte del Top 5% comercial se ubica a partir de `popularity >= 0.2900`.
2. **Saturación reciente del catálogo:** en 2025 se publicaron `7.16 millones` de pistas (más de `4.3x` el volumen de 2018). Mientras la tasa de entrada al Top 5% se mantuvo entre `5.11%` y `5.48%` de 2018 a 2024, en 2025 bajó a `4.36%`.
3. **Peso de los metadatos de género:** el cruce con la taxonomía de géneros (mediante Joins y SQL en Polars) reveló `7.40 millones` de canciones sin etiqueta (`<UNK>`). En lugar de imputarlas o borrarlas, se mantuvieron como señal: su tasa de éxito cae a `1.33%`, mientras que el `95.67%` de los hits tiene género asignado.
4. **Distorsión por contenido hablado:** gran parte del crecimiento reciente en volumen corresponde a audiolibros y lectura hablada (`writing` con `0.22%` de éxito, `lesen` con `0.06%`), lo que explica por qué el segmento no exitoso presenta mayor `speechiness` promedio (`0.155` frente a `0.115` en los éxitos).
5. **Relaciones no lineales en audio:** las correlaciones lineales individuales contra popularidad son muy bajas (`|r| <= 0.061`). Sin embargo, el análisis bivariado muestra una zona óptima clara entre **Energía `0.7–0.8` y Bailabilidad `0.9–1.0`**, donde la tasa de éxito sube a `8.17%`. Además, las canciones exitosas se masterizan en promedio `+1.62 dB` más fuerte (`-9.19 dB` vs. `-10.81 dB`) y son ligeramente más cortas (`3.46` vs. `3.64` minutos).

---

## Diseño del modelo y prevención de fuga de datos

Para simular condiciones reales previas a la publicación de un tema, se aplicaron tres restricciones estrictas:

- **Split temporal sin mezcla aleatoria:** entrenamiento en `1900–2023` (`31.86M` de canciones, prevalencia `5.13%`) y prueba en `2024–2026` (`13.09M`, prevalencia `4.87%`).
- **Bloqueo de variables contaminadas:** se excluyeron `popularity` (target), `artist_popularity` y `artist_idx` (reflejan fama acumulada posterior al lanzamiento y rompen la generalización en artistas nuevos), así como `release_year` para evitar memorización temporal.
- **Transformaciones ajustadas solo en Train:** tanto el umbral del Top 5% (`>= 0.2900`) como el *Target Encoding* con suavizado bayesiano sobre el género principal se calcularon exclusivamente con datos hasta 2023.

El modelo final utiliza **20 variables pre-lanzamiento**: propiedades acústicas, duración, indicadores de formato, interacciones no lineales (como `energia_x_baile`), presencia de género y estadísticas históricas suavizadas del género.

---

## Interpretabilidad

Mediante *Permutation Importance* evaluado directamente sobre el conjunto futuro (`2024–2026`), se midió qué variables explican realmente la capacidad discriminativa de `HistGradientBoosting`:

| Variable | Importancia (permutación) | Lectura práctica |
| :--- | :---: | :--- |
| `genero_tasa_exito_hist` | 0.2098 | Principal filtro: posicionamiento comercial del género |
| `loudness` | 0.0111 | Estándar competitivo de masterización |
| `duracion_min` | 0.0060 | Formato comercial / duración radial |
| `instrumentalness` | 0.0051 | Separación entre pistas vocales e instrumentales |
| `genero_log_volumen` | 0.0035 | Escala y densidad competitiva del nicho |

Otras variables como `acousticness`, `speechiness` y `danceability` aportan ajustes secundarios. La conclusión técnica es directa: el audio aislado no predice un hit, pero combinado con el género y el estándar de producción sirve para descartar de forma consistente el ruido masivo del catálogo.

---

## Limitaciones y trabajo futuro

- **Variables externas no observadas:** el dataset no contiene inversión publicitaria, tamaño previo de audiencia, inclusión en playlists editoriales ni tracción en redes sociales (TikTok/Reels). Esa información faltante explica la mayor parte del error residual (`129,334` falsos positivos y `8,003` falsos negativos al evaluar en el umbral fijo `0.50` con balanceo de clases).
- **Sesgo cold-start en géneros emergentes:** dado el peso de `genero_tasa_exito_hist`, microgéneros nuevos o sin historial reciben predicciones conservadoras. En un entorno productivo conviene reservar una cuota fija de escucha humana para propuestas fuera del ranking.
- **Fase 2 recomendada:** incorporar métricas tempranas de las primeras 72 horas post-lanzamiento, datos de audiencia previa del artista y calibración de probabilidades por territorio.

---

## Estructura del repositorio

```text
spotify-bigdata-prediccion-exitos/
├── notebook/             # Notebook principal con el pipeline end-to-end (Polars + ML)
├── images/               # Visualizaciones generadas (EDA, curvas ROC/PR e importancia)
├── requirements.txt      # Dependencias de Python
├── .gitignore            # Exclusión de archivos Parquet (5.41 GB), datasets y .env
├── LICENSE               # Licencia MIT
└── README.md
