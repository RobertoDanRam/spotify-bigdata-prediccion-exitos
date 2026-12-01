# Predicción de éxitos en Spotify con Big Data

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-CD792C)
![Parquet](https://img.shields.io/badge/Apache_Parquet-50ABF1)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)

## Resumen ejecutivo

**¿Podemos priorizar, antes del lanzamiento, canciones con potencial de entrar al 5 % más popular en Spotify?** Sí. En una evaluación retrospectiva de lanzamientos de 2024–2026, HistGradientBoosting consiguió una precisión del **19.71 %** en el 5 % de canciones mejor puntuadas, frente a una prevalencia del **4.83 %** en la muestra. El **Lift@5 % de 4.08×** equivale a encontrar alrededor de 10 éxitos frente a 2–3 por azar al seleccionar 50 de 1,000 demos. Es una estimación para orientar la revisión de A&R. El estudio mide popularidad observada, sin medir el efecto causal de una campaña.

## Arquitectura Big Data

1. **Ingesta.** Descarga del catálogo EMBeat desde Hugging Face en Parquet y del mapa de géneros en JSON. El notebook parte de **45,059,660 pistas**.
2. **Procesamiento.** Lectura diferida con Polars, auditoría de nulos y valores fuera de rango, y limpieza hasta **44,946,511 pistas**. Se escriben cinco particiones temporales Hive en Parquet, de aproximadamente **5.41 GB** en total. La poda de particiones acota las lecturas por periodo.
3. **Modelado.** Separación temporal de entrenamiento hasta 2023 y evaluación en 2024–2026. La popularidad define la etiqueta con el percentil 95 del tramo de entrenamiento (0.29), y se excluye de las entradas del modelo junto con la popularidad del artista. Las entradas usan señales acústicas, duración, formato y género.
4. **Evaluación.** Scikit-learn compara dos baselines, regresión logística e HistGradientBoosting sobre muestras determinísticas de 999,661 pistas de entrenamiento y 501,082 de prueba.

## Resultados en 2024–2026

| Modelo | ROC AUC | PR AUC | Precisión en el 5 % seleccionado | Lift@5 % |
| --- | ---: | ---: | ---: | ---: |
| Clase mayoritaria | 0.5000 | 0.0483 | 4.83 % | 1.00× |
| Azar estratificado | 0.4997 | 0.0483 | 3.56 % | 0.74× |
| Regresión logística | 0.7555 | 0.1368 | 18.82 % | 3.89× |
| **HistGradientBoosting** | **0.7667** | **0.1448** | **19.71 %** | **4.08×** |

El lift divide la precisión del 5 % seleccionado entre la prevalencia de éxitos en la muestra de prueba. Con el mejor modelo, esa selección captura el **20.4 %** de todos los éxitos observados en la muestra. La cohorte de 2026 contiene 21 pistas en el catálogo limpio, por lo que el resultado agregado refleja principalmente 2024 y 2025.

## Gráficas

![Distribución de popularidad](graficas/01_distribucion_popularidad.png)
![Evolución temporal del catálogo y tasa de éxito](graficas/02_evolucion_temporal_catalogo.png)
![Géneros con mayor tasa de éxito](graficas/03_top_generos_tasa_exito.png)
![Mapa de calor de energía y bailabilidad](graficas/04_heatmap_energia_bailabilidad.png)
![Perfil acústico comparativo](graficas/05_perfil_acustico_comparativo.png)
![Evaluación del modelo de clasificación](graficas/06_evaluacion_modelo_ml.png)
![Importancia de variables](graficas/07_importancia_variables.png)

## Reproducción

Consulta la ficha y las condiciones de acceso del [dataset EMBeat](https://huggingface.co/datasets/GD-Studio/embeat_45m_spotify_tracks). Inicia sesión y acepta las condiciones de acceso del dataset, publicado para estudio bajo CC BY-NC 4.0. La descarga requiere unos 9.5 GB y el procesamiento genera otros 5.41 GB de Parquet. Deja espacio libre adicional para dependencias y archivos temporales.

1. Clona la rama main y crea un entorno virtual con Python 3.14.
2. Instala las dependencias con los comandos de abajo.
3. Configura un token de lectura de Hugging Face en la variable de entorno HF_TOKEN antes de iniciar Jupyter. El notebook lee la variable al ejecutar la primera celda.
4. Abre [proyecto_final.ipynb](proyecto_final.ipynb) desde la raíz y ejecuta las celdas en orden. La descarga queda en datos_spotify/, el Parquet limpio en datos_limpios/ y las visualizaciones en graficas/. La celda de limpieza reconstruye datos_limpios/ cuando se vuelve a ejecutar.

~~~bash
git clone --branch main https://github.com/RobertoDanRam/spotify-bigdata-prediccion-exitos.git
cd spotify-bigdata-prediccion-exitos
python -m venv .venv
# Activa el entorno virtual para tu terminal antes de instalar.
python -m pip install -r requirements.txt
python -m jupyterlab proyecto_final.ipynb
~~~
