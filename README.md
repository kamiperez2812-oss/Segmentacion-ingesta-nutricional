# Segmentación nutricional mediante técnicas de clustering

## 1. Descripción del proyecto

Este proyecto tiene como propósito identificar segmentos de personas a partir de sus niveles de ingesta nutricional, utilizando técnicas de aprendizaje no supervisado.

A través de algoritmos de clustering, se busca encontrar patrones de similitud en los indicadores de ingesta de nutrientes y posteriormente caracterizar los grupos identificados mediante variables sociodemográficas, hábitos, indicadores de sintomatología y diagnósticos.

El proyecto utiliza un conjunto de datos obtenido de Kaggle: [Vitamin Deficiency Disease Prediction Dataset](https://www.kaggle.com/datasets/nudratabbas/vitamin-deficiency-disease-prediction-dataset).

## 2. ¿Por qué se desarrolla este proyecto?

La segmentación permite identificar grupos de personas con patrones de ingesta nutricional similares, facilitando el análisis de sus características y diferencias.

A diferencia de un modelo supervisado, este enfoque no utiliza un diagnóstico como variable objetivo para construir los grupos. En su lugar, identifica estructuras y patrones directamente a partir de los indicadores nutricionales.

Posteriormente, se utilizan variables complementarias para interpretar y caracterizar los segmentos encontrados.

## 3. Metodología

El desarrollo del proyecto se organiza en las siguientes etapas:

1. **Análisis exploratorio (EDA):** revisión de la estructura de los datos, identificación de valores faltantes, análisis de distribuciones y selección de variables relevantes.

2. **Preparación de datos:** limpieza, tratamiento de valores faltantes, selección de variables, división de los datos en entrenamiento (80 %) y prueba (20 %), e implementación del preprocesamiento.

3. **Entrenamiento y evaluación:** construcción y comparación de los algoritmos K-Means y Gaussian Mixture Model (GMM), utilizando métricas internas de clustering.

4. **Caracterización:** análisis de las características nutricionales, sociodemográficas, hábitos, sintomatología y diagnósticos de los segmentos identificados.

### Variables utilizadas para la segmentación

Se seleccionaron ocho indicadores de ingesta nutricional expresados como porcentaje de la ingesta diaria recomendada (RDA):

- Vitamina A
- Vitamina C
- Vitamina D
- Vitamina E
- Vitamina B12
- Folato
- Calcio
- Hierro

Las variables complementarias y el diagnóstico se reservaron para la caracterización de los segmentos y no participaron en el entrenamiento del modelo.

### Algoritmos evaluados

- **K-Means:** agrupa las observaciones según su proximidad a los centroides.
- **Gaussian Mixture Model (GMM):** identifica grupos mediante distribuciones probabilísticas.

Se seleccionó K-Means con tres clusters como modelo final, debido a su mejor desempeño relativo en las métricas internas evaluadas sobre el conjunto de prueba.

La selección también consideró la posibilidad de obtener tres segmentos para realizar una caracterización más detallada.

## 4. Estructura del proyecto

```text
segmentacion_nutricional/
│
|__ reports /
|   |__ graficos
|   |__ articulo
| 
├── config.json
├── README.md
├── requirements.txt
│
├── datalake/
│   ├── raw/
│   └── processed/
│       └── resultados/
│
├── models/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preparacion.ipynb
│   ├── 03_entrenamiento.ipynb
│   └── 04_caracterizacion.ipynb
│
└── src/
    ├── __init__.py
    ├── datos.py
    ├── modelo.py
    ├── evaluacion.py
    ├── visualizacion.py
    └── ejecucion.py
```

### Descripción de los componentes

- **config.json:** centraliza los parámetros, variables, rutas y configuraciones del proyecto.
- **datalake/:** almacena los datos originales, procesados y resultados generados.
- **models/:** contiene el modelo final entrenado.
- **notebooks/:** documenta las etapas de análisis, preparación, entrenamiento y caracterización.
- **src/:** contiene las funciones y componentes reutilizables para la gestión de datos, entrenamiento, evaluación y visualización.

## 5. Instalación y ejecución

### Requisitos previos

- Python instalado.
- Git.
- Acceso al dataset de Kaggle.

### 5.1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd segmentacion_nutricional
```

### 5.2. Crear y activar el entorno virtual

En Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 5.3. Instalar las dependencias

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5.4. Configurar el acceso a Kaggle

El proyecto utiliza KaggleHub para descargar el conjunto de datos. Es necesario contar con acceso a Kaggle y configurar las credenciales correspondientes cuando sean requeridas.

### 5.5. Ejecutar el proyecto

Desde el directorio raíz del repositorio, ejecutar:

```bash
python -m src.ejecucion
```

Este comando inicia el flujo de ejecución definido en el módulo `src.ejecucion`, que coordina los procesos implementados en los módulos del proyecto.


### 5.6. Ejecutar los notebooks

Los notebooks deben ejecutarse en el siguiente orden:

| Orden | Notebook | Descripción |
|---|---|---|
| 1 | `01_eda.ipynb` | Análisis exploratorio de los datos. |
| 2 | `02_preparacion.ipynb` | Limpieza, preprocesamiento y partición de los datos. |
| 3 | `03_entrenamiento.ipynb` | Entrenamiento, evaluación y selección del modelo. |
| 4 | `04_caracterizacion.ipynb` | Perfilamiento e interpretación de los segmentos. |

Se recomienda ejecutar todas las celdas de cada notebook antes de continuar con el siguiente, ya que algunas etapas generan archivos que son utilizados posteriormente.

## 6. Resultados

La evaluación de los modelos sobre el conjunto de prueba permitió obtener los siguientes resultados:

| Métrica | K-Means | GMM |
|---|---:|---:|
| Silhouette | 0.2232 | 0.1898 |
| Davies-Bouldin | 1.8745 | 1.8921 |
| Calinski-Harabasz | 288.2691 | 257.4257 |

A partir de esta comparación se seleccionó K-Means con tres clusters como modelo final.

Los segmentos identificados presentan las siguientes características generales:

- **Cluster 0:** menores niveles de ingesta nutricional, asociado principalmente a ingresos bajos y predominancia de dieta vegana. Además, presenta una mayor frecuencia de síntomas como fatiga, palidez y entumecimiento u hormigueo, con proporciones cercanas al 50 % de la población.
- **Cluster 1:** mayores niveles de ingesta nutricional, asociado principalmente a ingresos medios y dietas vegetarianas.
- **Cluster 2:** mayor presencia de ingresos altos y dietas omnívoras y pescetarianas. Se caracteriza por una menor frecuencia de sintomatología: menos del 10 % de la población presenta síntomas como fatiga, palidez y entumecimiento u hormigueo. Asimismo, aproximadamente el 80 % tiene un diagnóstico saludable.

Los resultados representan patrones y asociaciones identificados en el conjunto de datos. No permiten establecer relaciones causales entre las características sociodemográficas, los hábitos alimentarios, las ingestas nutricionales y el estado de salud.

---

**Nota:** la calidad de la separación entre clusters es limitada, por lo que los resultados deben interpretarse considerando las métricas de evaluación y el análisis de caracterización.