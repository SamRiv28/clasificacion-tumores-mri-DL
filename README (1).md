# Clasificación de tumores cerebrales en resonancias magnéticas (MRI) con Deep Learning

Proyecto final de la materia **Deep Learning** · Autora: Sandra Rivera

> **Aviso:** este es un ejercicio académico. Los modelos **no** son una herramienta de diagnóstico clínico.

[![Abrir exploración en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USUARIO/REPOSITORIO/blob/main/notebooks/01_exploracion_mri.ipynb)
[![Abrir entrenamiento en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USUARIO/REPOSITORIO/blob/main/notebooks/02_entrenamiento_y_evaluacion_mri.ipynb)

<!-- Reemplaza USUARIO y REPOSITORIO por los de tu repositorio de GitHub. -->

## 1. Problema y objetivo
Clasificar una imagen de resonancia magnética cerebral en una de 4 clases: `glioma`, `meningioma`, `pituitary` (tumor pituitario) y `notumor` (sin tumor).

- **Entrada:** una imagen de MRI (1 canal, 224×224 tras el preprocesamiento).
- **Salida:** una probabilidad por clase; la predicción es la de mayor probabilidad.
- **Objetivo:** comparar tres técnicas de Deep Learning supervisado y analizar si aprenden el tumor o algún atajo del conjunto de datos (por ejemplo, diferencias de origen entre las imágenes).

## 2. Dataset
- **Fuente:** [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).
- **Versión usada:** 7,200 imágenes, 1,800 por clase. Viene dividido en carpetas `Training` y `Testing`.
- **El dataset no se incluye en este repositorio.** Las notebooks lo descargan automáticamente con `kagglehub`. Si te pide credenciales, configura `KAGGLE_USERNAME` y `KAGGLE_KEY`, o descárgalo manualmente desde el enlace y ajusta la ruta `ROOT` en la notebook 02. Consulta la licencia en la página del dataset.

## 3. Estructura del repositorio
```
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_exploracion_mri.ipynb                  # exploración de datos
│   └── 02_entrenamiento_y_evaluacion_mri.ipynb   # preprocesamiento, modelos, experimentos y evaluación final
└── presentacion/
    └── presentacion_final.pdf
```

## 4. Cómo reproducir
1. Abre la notebook en Google Colab (botones de arriba) y activa una GPU: *Entorno de ejecución → Cambiar tipo de entorno → GPU*.
2. Ejecuta **`01_exploracion_mri.ipynb`** completa (descarga el dataset y genera la exploración).
3. Ejecuta **`02_entrenamiento_y_evaluacion_mri.ipynb`** completa y en orden (*Ejecutar todo*). Genera `particion.csv`, la carpeta `checkpoints/` con los pesos, y los archivos `resumen_validacion.csv`, `experimentos_batch_lr.csv` y `resultados_test.csv`.
4. Para ejecutar en local: `pip install -r requirements.txt`.

**Tiempos aproximados** (GPU de Colab): entrenamiento de la CNN ≈ 19 min, ResNet50 ≈ 17 min y EfficientNet-B0 ≈ 10 min. Los experimentos de batch y learning rate (sección 10.5) son los más largos; se pueden omitir con las banderas `RUN_EFFNET_BATCH`, `RUN_EFFNET_LR` y `RUN_CNN_BATCH`.

**Reproducibilidad:** semilla fija (42) y partición guardada en `particion.csv`. Las operaciones en GPU pueden no ser del todo deterministas, así que los números pueden variar ligeramente entre ejecuciones.

**Versiones:** TensorFlow 2.21.0 y Keras 3.13.2.

## 5. Metodología
- **Limpieza:** se eliminaron 187 duplicados exactos (MD5), quedando 7,013 imágenes.
- **Partición:** prueba = carpeta `Testing` original (1,584 imágenes, usada una sola vez al final); `Training` se divide en entrenamiento (4,614) y validación (815), estratificada y con semilla 42.
- **Preprocesamiento:** escala de grises, recorte del fondo, normalización de contraste por percentiles, relleno a cuadrado y redimensionado a 224×224.
- **Aumento de datos** (solo en entrenamiento): rotación ±11°, traslación 5 %, zoom 10 % y contraste 10 %; sin volteos, porque el dataset mezcla planos de corte.
- **Modelos:**
  - **A:** CNN propia desde cero (4 bloques convolucionales; 1.18 M de parámetros).
  - **B:** ResNet50 preentrenada en ImageNet, con fine-tuning en dos fases (23.6 M de parámetros).
  - **C:** EfficientNet-B0 preentrenada en ImageNet, con fine-tuning en dos fases (4.05 M de parámetros).
- **Entrenamiento:** Adam, entropía cruzada, se conserva la época con mejor F1 macro en validación.
- **Métricas:** F1 macro (principal), accuracy, accuracy balanceada, precisión y recall macro, MCC, AUC macro, log-loss, matrices de confusión, F1 por clase y tiempos de entrenamiento e inferencia.
- **Análisis adicional:** Grad-CAM, experimentos con distintos tamaños de lote y tasas de aprendizaje, y distribución de probabilidades de predicción de aciertos y errores por clase.

## 6. Resultados
### Validación (815 imágenes, una corrida por modelo)
| Modelo | Parámetros | Tiempo de entrenamiento | Accuracy | F1 macro |
|---|---|---|---|---|
| A. CNN desde cero | 1.18 M | 19.1 min | 0.887 | 0.887 |
| B. ResNet50 | 23.60 M | 17.2 min | 0.973 | 0.973 |
| C. EfficientNet-B0 | 4.05 M | 10.1 min | 0.984 | 0.984 |

### Prueba (1,584 imágenes)
**[Pegar aquí la tabla de la sección 10.6 de la notebook 02 una vez ejecutada, y actualizar este texto con los hallazgos reales.]**

## 7. Limitaciones
- Una sola corrida por modelo; diferencias de 1–2 puntos pueden deberse al azar (con 815 imágenes de validación, el margen de error es de ≈ ±1 punto).
- La mejor época se elige con el mismo conjunto de validación en que se reporta, lo que infla un poco los resultados.
- El dataset no incluye ID de paciente: puede haber cortes casi idénticos de un mismo paciente en distintas particiones.
- La clase `notumor` proviene, según la descripción del dataset, de otra fuente que las clases con tumor, lo que permite atajos (tamaño, brillo). El preprocesamiento reduce, pero no elimina, esa posibilidad.
- Los hiperparámetros son valores estándar; no se hizo una búsqueda sistemática.
- No hay máscaras del tumor, por lo que Grad-CAM no se puede verificar objetivamente.

## 8. Referencias
- Tan, M. y Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML. https://arxiv.org/abs/1905.11946
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
- [Brain Tumor MRI Dataset, Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
