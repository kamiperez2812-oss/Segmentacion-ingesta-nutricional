
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from src.datos import PreprocesadorDataFrame
import logging

logger = logging.getLogger(__name__)


def crear_preprocesador(configuracion: dict) -> Pipeline:
    """
    Construye el pipeline de preprocesamiento utilizando
    los parámetros definidos en la configuración del proyecto.

    Parameters
    ----------
    configuracion : dict
        Configuración general del proyecto, incluyendo los
        tipos de variables y los parámetros de preprocesamiento.

    Returns
    -------
    Pipeline
        Pipeline de scikit-learn con el preprocesador configurado.
    """

    variables = configuracion["variables"]
    preprocesamiento = configuracion["preprocesamiento"]

    # Evitar variables duplicadas entre grupos numéricos e ingesta.
    columnas_numericas = list(
        dict.fromkeys(
            variables["numericas"] + variables["ingesta"]
        )
    )

    preprocesador = PreprocesadorDataFrame(
        columnas_numericas=columnas_numericas,
        columnas_categoricas=variables["categoricas"],
        columnas_binarias=variables["binarias"],
        columna_objetivo=variables["columna_objetivo"],
        umbral_nulos=preprocesamiento["umbral_nulos"],
        estrategias_imputacion=preprocesamiento["estrategias_imputacion"],
        metodo_escalado=preprocesamiento["escalado"],
        valores_constantes=preprocesamiento["valores_constantes"]
    )

    return Pipeline([
        ("preprocesamiento", preprocesador)
    ])



def crear_modelo_kmeans(configuracion: dict, numero_clusters: int | None = None) -> KMeans:
    """
    Construye un modelo K-Means.

    Parameters
    ----------
    configuracion : dict
        Configuración general del proyecto.
    numero_clusters : int | None
        Número de clusters. Si no se especifica,
        utiliza el valor definido en config.json.

    Returns
    -------
    KMeans
        Modelo K-Means sin preprocesamiento.
    """

    parametros = configuracion["modelos"]["kmeans"]

    if numero_clusters is None:
        numero_clusters = parametros["numero_clusters"]

    modelo = KMeans(
        n_clusters=numero_clusters,
        n_init=parametros["numero_inicializaciones"],
        random_state=configuracion["proyecto"]["semilla_aleatoria"]
    )

    return modelo


def crear_modelo_gmm(configuracion: dict, numero_clusters: int | None = None) -> GaussianMixture:
    """
    Construye un modelo Gaussian Mixture Model.

    Parameters
    ----------
    configuracion : dict
        Configuración general del proyecto.
    numero_clusters : int | None
        Número de componentes. Si no se especifica,
        utiliza el valor definido en config.json.

    Returns
    -------
    GaussianMixture
        Modelo GMM sin preprocesamiento.
    """

    parametros = configuracion["modelos"]["gmm"]

    if numero_clusters is None:
        numero_clusters = parametros["numero_clusters"]

    modelo = GaussianMixture(
        n_components=numero_clusters,
        covariance_type=parametros["tipo_covarianza"],
        n_init=parametros["numero_inicializaciones"],
        random_state=configuracion["proyecto"]["semilla_aleatoria"]
    )

    return modelo


def entrenar_modelo(modelo: BaseEstimator, datos_entrenamiento: pd.DataFrame) -> BaseEstimator:
    """
    Entrena un modelo de clustering con los datos preparados.

    Parameters
    ----------
    modelo : BaseEstimator
        Modelo de clustering.
    datos_entrenamiento : pd.DataFrame
        Variables de ingesta previamente preparadas.

    Returns
    -------
    BaseEstimator
        Modelo entrenado.
    """

    modelo.fit(datos_entrenamiento)

    return modelo
