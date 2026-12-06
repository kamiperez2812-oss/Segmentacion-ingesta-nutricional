
import json
import joblib
import pandas as pd
import logging
from rich.logging import RichHandler
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.datos import (obtener_ruta,descargar_datos,cargar_datos,validar_columnas,limpiar_datos,seleccionar_variables_ingesta)
from src.modelo import (crear_preprocesador,crear_modelo_kmeans,crear_modelo_gmm,entrenar_modelo)
from src.evaluacion import (predecir_cluster,calcular_metricas,comparar_modelos,seleccionar_modelo,guardar_metricas)

def configurar_logs() -> None:
    """
    Configura el sistema de logs del proyecto utilizando Rich.

    Returns
    -------
    None
        Configura el formato, nivel y presentación de los logs.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%H:%M:%S]",
        handlers=[
            RichHandler(
                rich_tracebacks=True,
                show_time=True,
                show_level=True,
                show_path=False,
                markup=True
            )
        ]
    )

def cargar_configuracion(ruta_configuracion: str = "config.json") -> dict:
    """
    Carga la configuración general del proyecto desde un archivo JSON.

    Parameters
    ----------
    ruta_configuracion : str, default="config.json"
        Ruta relativa o absoluta del archivo de configuración.

    Returns
    -------
    dict
        Diccionario con los parámetros y configuraciones del proyecto.
    """

    ruta = obtener_ruta(ruta_configuracion)

    with open(ruta, "r", encoding="utf-8") as archivo:
        configuracion = json.load(archivo)

    return configuracion


def preparar_datos(configuracion: dict) -> tuple:
    """
    Descarga, carga, valida, limpia y divide los datos en
    conjuntos de entrenamiento y prueba.

    Parameters
    ----------
    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    tuple
        DataFrames correspondientes a los conjuntos de
        entrenamiento y prueba.
    """

    # Descarga y carga.
    descargar_datos(configuracion)
    datos = cargar_datos(configuracion)

    # Validación y limpieza inicial.
    validar_columnas(datos, configuracion)
    datos = limpiar_datos(datos, configuracion)

    # División de los datos.
    entrenamiento = configuracion["entrenamiento"]
    semilla = configuracion["proyecto"]["semilla_aleatoria"]

    datos_entrenamiento, datos_prueba = train_test_split(
        datos,
        test_size=entrenamiento["tamano_prueba"],
        random_state=semilla
    )

    return datos_entrenamiento, datos_prueba


def preprocesar_datos(datos_entrenamiento: pd.DataFrame, datos_prueba: pd.DataFrame, configuracion: dict) -> tuple:
    """
    Ajusta el preprocesador con los datos de entrenamiento
    y transforma ambos conjuntos utilizando los mismos
    parámetros aprendidos.

    Parameters
    ----------
    datos_entrenamiento : pd.DataFrame
        Datos destinados al entrenamiento.

    datos_prueba : pd.DataFrame
        Datos reservados para la evaluación final.

    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    tuple
        Contiene el preprocesador ajustado, los datos de
        entrenamiento transformados y los datos de prueba
        transformados.
    """

    preprocesador = crear_preprocesador(configuracion)

    entrenamiento_procesado = preprocesador.fit_transform(
        datos_entrenamiento
    )

    prueba_procesada = preprocesador.transform(
        datos_prueba
    )

    return (
        preprocesador,
        entrenamiento_procesado,
        prueba_procesada
    )


def entrenar_modelos(X_entrenamiento: pd.DataFrame,configuracion: dict) -> dict:
    """
    Construye y entrena los modelos K-Means y GMM.

    Parameters
    ----------
    X_entrenamiento : pd.DataFrame
        Variables de ingesta preprocesadas del conjunto
        de entrenamiento.

    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    dict
        Diccionario con los modelos entrenados, identificados
        por su nombre.
    """

    modelos = {
        "K-Means": crear_modelo_kmeans(configuracion),
        "GMM": crear_modelo_gmm(configuracion)
    }

    modelos_entrenados = {}

    for nombre, modelo in modelos.items():

        print(f"Entrenando modelo: {nombre}")

        modelos_entrenados[nombre] = entrenar_modelo(
            modelo,
            X_entrenamiento
        )

    return modelos_entrenados


def evaluar_modelos(modelos: dict,X_entrenamiento: pd.DataFrame) -> pd.DataFrame:
    """
    Evalúa y compara los modelos entrenados utilizando
    métricas internas de clustering sobre entrenamiento.

    Parameters
    ----------
    modelos : dict
        Diccionario con los modelos previamente entrenados.

    X_entrenamiento : pd.DataFrame
        Variables de ingesta preprocesadas del conjunto
        de entrenamiento.

    Returns
    -------
    pd.DataFrame
        Tabla comparativa con las métricas de evaluación
        de cada modelo.
    """

    resultados = []

    for nombre, modelo in modelos.items():

        etiquetas = predecir_cluster(
            modelo,
            X_entrenamiento
        )

        metricas = calcular_metricas(
            modelo,
            X_entrenamiento,
            etiquetas,
            nombre
        )

        resultados.append(metricas)

    return comparar_modelos(resultados)



def evaluar_modelo_prueba(modelo,X_prueba: pd.DataFrame,nombre_modelo: str) -> dict:
    """
    Evalúa el modelo seleccionado utilizando el conjunto
    de prueba reservado.

    Parameters
    ----------
    modelo : BaseEstimator
        Modelo de clustering previamente entrenado.

    X_prueba : pd.DataFrame
        Variables de ingesta preprocesadas del conjunto
        de prueba.

    nombre_modelo : str
        Nombre identificador del modelo seleccionado.

    Returns
    -------
    dict
        Diccionario con las métricas de evaluación
        calculadas sobre el conjunto de prueba.
    """

    etiquetas = predecir_cluster(
        modelo,
        X_prueba
    )

    metricas = calcular_metricas(
        modelo,
        X_prueba,
        etiquetas,
        nombre_modelo
    )

    # La inercia almacenada en K-Means corresponde
    # al entrenamiento, no al conjunto de prueba.
    metricas.pop("inercia", None)

    return metricas


def guardar_modelo_final(modelo,preprocesador,configuracion: dict) -> Path:
    """
    Guarda el modelo seleccionado junto con el preprocesador
    ajustado para garantizar que futuras observaciones
    reciban las mismas transformaciones.

    Parameters
    ----------
    modelo : BaseEstimator
        Modelo de clustering seleccionado y entrenado.

    preprocesador : Pipeline
        Pipeline de preprocesamiento ajustado con
        los datos de entrenamiento.

    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    Path
        Ruta del archivo que contiene el modelo y
        el preprocesador.
    """

    ruta = obtener_ruta(
        Path(configuracion["rutas"]["directorio_modelos"])
        / configuracion["rutas"]["nombre_modelo_final"]
    )

    ruta.parent.mkdir(parents=True, exist_ok=True)

    artefacto = {
        "modelo": modelo,
        "preprocesador": preprocesador
    }

    joblib.dump(artefacto, ruta)

    print(f"Modelo final guardado en: {ruta}")

    return ruta


def ejecutar_proyecto(ruta_configuracion: str = "config.json") -> dict:
    """
    Ejecuta el flujo completo del proyecto de segmentación
    nutricional.

    El proceso incluye preparación de datos, preprocesamiento,
    entrenamiento, comparación, evaluación final y
    almacenamiento del modelo seleccionado.

    Parameters
    ----------
    ruta_configuracion : str, default="config.json"
        Ruta del archivo JSON de configuración.

    Returns
    -------
    dict
        Diccionario con los modelos entrenados, el modelo
        seleccionado, las métricas de evaluación y el
        preprocesador ajustado.
    """

    # 1. Cargar configuración.
    configuracion = cargar_configuracion(
        ruta_configuracion
    )

    # 2. Preparar datos.
    datos_entrenamiento, datos_prueba = preparar_datos(
        configuracion
    )

    # 3. Preprocesar datos.
    (
        preprocesador,
        entrenamiento_procesado,
        prueba_procesada
    ) = preprocesar_datos(
        datos_entrenamiento,
        datos_prueba,
        configuracion
    )

    # 4. Seleccionar variables de ingesta.
    X_entrenamiento = seleccionar_variables_ingesta(
        entrenamiento_procesado,
        configuracion
    )

    X_prueba = seleccionar_variables_ingesta(
        prueba_procesada,
        configuracion
    )

    # 5. Entrenar modelos.
    modelos = entrenar_modelos(
        X_entrenamiento,
        configuracion
    )

    # 6. Comparar modelos con entrenamiento.
    comparacion = evaluar_modelos(
        modelos,
        X_entrenamiento
    )

    guardar_metricas(
        comparacion,
        configuracion,
        "comparacion_modelos_entrenamiento.csv"
    )

    # 7. Seleccionar modelo.
    nombre_seleccionado = seleccionar_modelo(comparacion)

    modelo_seleccionado = modelos[nombre_seleccionado]

    print(f"Modelo seleccionado: {nombre_seleccionado}")

    # 8. Evaluar el modelo seleccionado en prueba.
    metricas_prueba = evaluar_modelo_prueba(
        modelo_seleccionado,
        X_prueba,
        nombre_seleccionado
    )

    comparacion_prueba = pd.DataFrame([metricas_prueba])

    guardar_metricas(
        comparacion_prueba,
        configuracion,
        "evaluacion_modelo_prueba.csv"
    )

    # 9. Guardar modelo y preprocesador.
    ruta_modelo = guardar_modelo_final(
        modelo_seleccionado,
        preprocesador,
        configuracion
    )

    print("\nProceso de segmentación finalizado.")

    return {
        "modelos": modelos,
        "modelo_seleccionado": nombre_seleccionado,
        "comparacion_entrenamiento": comparacion,
        "metricas_prueba": metricas_prueba,
        "preprocesador": preprocesador,
        "ruta_modelo": ruta_modelo
    }



if __name__ == "__main__":

    configurar_logs()

    resultados = ejecutar_proyecto()
