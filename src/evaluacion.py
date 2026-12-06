
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (silhouette_score,davies_bouldin_score,calinski_harabasz_score)
import logging

logger = logging.getLogger(__name__)

def predecir_cluster(modelo: BaseEstimator, datos: pd.DataFrame) -> np.ndarray:
    """
    Asigna cada observación al cluster correspondiente.

    Parameters
    ----------
    modelo : BaseEstimator
        Modelo de clustering previamente entrenado.

    datos : pd.DataFrame
        Datos preprocesados sobre los cuales se realizarán
        las asignaciones.

    Returns
    -------
    np.ndarray
        Arreglo con la etiqueta de cluster asignada
        a cada observación.
    """

    return modelo.predict(datos)



def calcular_metricas(modelo: BaseEstimator, datos: pd.DataFrame, etiquetas: np.ndarray, nombre_modelo: str) -> dict:
    """
    Calcula las métricas internas de evaluación del modelo
    de clustering.

    Las métricas permiten evaluar la cohesión y separación
    de los clusters. Adicionalmente, calcula métricas
    específicas según el algoritmo utilizado.

    Parameters
    ----------
    modelo : BaseEstimator
        Modelo de clustering previamente entrenado.

    datos : pd.DataFrame
        Datos preprocesados utilizados para calcular
        las métricas.

    etiquetas : np.ndarray
        Etiquetas de cluster asignadas a cada observación.

    nombre_modelo : str
        Nombre identificador del modelo evaluado.

    Returns
    -------
    dict
        Diccionario con el nombre del modelo, número de
        clusters y métricas de evaluación.

        Incluye:
        - silhouette: coeficiente de Silhouette.
        - davies_bouldin: índice Davies-Bouldin.
        - calinski_harabasz: índice Calinski-Harabasz.
        - inercia: disponible para K-Means.
        - log_likelihood: disponible para GMM.
    """

    numero_clusters = len(np.unique(etiquetas))
    numero_observaciones = len(etiquetas)

    if numero_clusters < 2 or numero_clusters >= numero_observaciones:
        raise ValueError(
            "Se necesitan al menos 2 clusters y menos clusters "
            "que observaciones para calcular las métricas."
        )

    metricas = {
        "modelo": nombre_modelo,
        "numero_clusters": numero_clusters,
        "silhouette": silhouette_score(datos, etiquetas),
        "davies_bouldin": davies_bouldin_score(datos, etiquetas),
        "calinski_harabasz": calinski_harabasz_score(datos, etiquetas)
    }

    # Métrica específica de K-Means.
    if hasattr(modelo, "cluster_centers_"):
        centros = modelo.cluster_centers_
        distancias = datos.to_numpy() - centros[etiquetas]
        metricas["inercia"] = np.sum(distancias ** 2)

    # Métrica específica de GMM.
    if hasattr(modelo, "lower_bound_"):
        metricas["log_likelihood"] = modelo.score(datos)

    return metricas



def comparar_modelos(resultados: list[dict]) -> pd.DataFrame:
    """
    Consolida los resultados de evaluación de diferentes
    modelos de clustering en una tabla comparativa.

    Los modelos se ordenan de mayor a menor según
    el coeficiente de Silhouette.

    Parameters
    ----------
    resultados : list[dict]
        Lista de diccionarios con las métricas calculadas
        para cada modelo mediante calcular_metricas().

    Returns
    -------
    pd.DataFrame
        DataFrame con los resultados comparativos
        de los modelos evaluados.
    """

    comparacion = pd.DataFrame(resultados)

    return comparacion.sort_values(
        by="silhouette",
        ascending=False
    ).reset_index(drop=True)


def seleccionar_modelo(
    comparacion: pd.DataFrame
) -> str:
    """
    Identifica el modelo con el mayor coeficiente
    de Silhouette dentro de la tabla comparativa.

    La selección obtenida es una referencia cuantitativa
    y debe complementarse con el análisis de las demás
    métricas y la interpretación de los clusters.

    Parameters
    ----------
    comparacion : pd.DataFrame
        Tabla comparativa generada mediante
        comparar_modelos().

    Returns
    -------
    str
        Nombre del modelo con el mayor coeficiente
        de Silhouette.
    """

    if comparacion.empty:
        raise ValueError(
            "No hay resultados disponibles para seleccionar un modelo."
        )

    indice = comparacion["silhouette"].idxmax()

    return comparacion.loc[indice, "modelo"]



def guardar_metricas(comparacion: pd.DataFrame, configuracion: dict, nombre_archivo: str = "comparacion_modelos.csv") -> None:
    """
    Guarda la tabla comparativa de métricas en formato CSV.

    El archivo se almacena en el directorio de resultados
    definido en config.json.

    Parameters
    ----------
    comparacion : pd.DataFrame
        Tabla con las métricas de evaluación de los modelos.

    configuracion : dict
        Configuración general del proyecto. Debe contener
        la ruta del directorio de resultados.

    nombre_archivo : str, default="comparacion_modelos.csv"
        Nombre del archivo CSV que se generará.

    Returns
    -------
    None
        La función guarda el archivo y no retorna ningún valor.
    """

    from src.datos import obtener_ruta

    directorio = obtener_ruta(
        configuracion["rutas"]["directorio_resultados"]
    )

    directorio.mkdir(parents=True, exist_ok=True)

    ruta_archivo = directorio / nombre_archivo

    comparacion.to_csv(
        ruta_archivo,
        index=False,
        encoding="utf-8-sig"
    )

    logger.info(f"✅ Resultados guardados en: {ruta_archivo}")
