import shutil
import kagglehub
import pandas as pd
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler,MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import logging


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)

def obtener_ruta(ruta: str | Path) -> Path:
    """
    Obtiene la ruta absoluta de un archivo o directorio.

    Parameters
    ----------
    ruta : str | Path
        Ruta relativa o absoluta.

    Returns
    -------
    Path
        Ruta absoluta del recurso.
    """
    ruta = Path(ruta)

    if ruta.is_absolute():
        return ruta

    return DIRECTORIO_PROYECTO / ruta

def descargar_datos(configuracion: dict) -> Path:
    """
    Descarga el dataset de Kaggle si el archivo original no existe en raw.

    Parameters
    ----------
    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    Path
        Ruta del archivo CSV almacenado en datalake/raw.
    """
    rutas = configuracion["rutas"]
    datos = configuracion["datos"]

    directorio_raw = obtener_ruta(rutas["directorio_raw"])
    ruta_archivo = directorio_raw / rutas["nombre_archivo_raw"]

    # Si el archivo ya existe, se omite la descarga.
    if ruta_archivo.exists():
        logger.info("✅ Los datos ya existen. Se omite la descarga.")
        return ruta_archivo

    logger.info("📥 Descargando dataset desde Kaggle...")

    directorio_raw.mkdir(parents=True, exist_ok=True)

    ruta_descarga = Path(
        kagglehub.dataset_download(
            datos["identificador_dataset"]
        )
    )

    ruta_origen = ruta_descarga / datos["nombre_archivo"]

    if not ruta_origen.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo esperado en la descarga: "
            f"{ruta_origen}"
        )

    shutil.copy2(ruta_origen, ruta_archivo)

    logger.info(f"✅ Dataset almacenado en: {ruta_archivo}")

    return ruta_archivo


def cargar_datos(configuracion: dict) -> pd.DataFrame:
    """
    Carga el dataset original desde el directorio raw.

    Parameters
    ----------
    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    pd.DataFrame
        Dataset original cargado en memoria.
    """
    rutas = configuracion["rutas"]

    ruta_archivo = (
        obtener_ruta(rutas["directorio_raw"])
        / rutas["nombre_archivo_raw"]
    )

    if not ruta_archivo.is_file():
        raise FileNotFoundError(
            "No se encontró el dataset. Ejecuta primero descargar_datos()."
        )

    return pd.read_csv(ruta_archivo)


def validar_columnas(
    datos: pd.DataFrame,
    configuracion: dict
) -> None:
    """
    Verifica que el dataset contenga las columnas requeridas.

    Parameters
    ----------
    datos : pd.DataFrame
        Dataset que se desea validar.
    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    None
        No retorna valores. Genera un error si faltan columnas.
    """
    variables = configuracion["variables"]

    columnas_requeridas = (
        variables["ingesta"]
        + variables["numericas"]
        + variables["categoricas"]
        + variables["binarias"]
        + [variables["columna_objetivo"]]
    )

    columnas_faltantes = [
        columna
        for columna in columnas_requeridas
        if columna not in datos.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            f"El dataset no contiene las siguientes columnas: "
            f"{columnas_faltantes}"
        )


def limpiar_datos(datos: pd.DataFrame,configuracion: dict) -> pd.DataFrame:
    """
    Elimina registros duplicados y conserva las variables
    definidas en config.json.

    No modifica los valores nulos ni realiza imputaciones.

    Parameters
    ----------
    datos : pd.DataFrame
        Dataset original.
    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    pd.DataFrame
        Dataset sin duplicados y con las columnas seleccionadas.
    """

    variables = configuracion["variables"]

    columnas = (
        variables["ingesta"]
        + variables["numericas"]
        + variables["categoricas"]
        + variables["binarias"]
        + [variables["columna_objetivo"]]
    )

    columnas = list(dict.fromkeys(columnas))

    datos_limpios = datos[columnas].copy()

    cantidad_duplicados = datos_limpios.duplicated().sum()

    datos_limpios = (
        datos_limpios
        .drop_duplicates()
        .reset_index(drop=True)
    )

    logger.info(f"Registros duplicados eliminados: {cantidad_duplicados}")
    logger.info(f"Dimensiones de los datos limpios: {datos_limpios.shape}")

    return datos_limpios



def seleccionar_variables_ingesta(datos: pd.DataFrame,configuracion: dict) -> pd.DataFrame:
    """
    Selecciona las variables nutricionales utilizadas
    en el proceso de clustering.

    Parameters
    ----------
    datos : pd.DataFrame
        Dataset de entrada.
    configuracion : dict
        Configuración general del proyecto.

    Returns
    -------
    pd.DataFrame
        Dataset con las variables de ingesta.
    """

    columnas = configuracion["variables"]["ingesta"]

    columnas_faltantes = [
        columna
        for columna in columnas
        if columna not in datos.columns
    ]

    if columnas_faltantes:
        raise ValueError(
            f"No se encontraron las siguientes variables de ingesta: "
            f"{columnas_faltantes}"
        )

    return datos[columnas].copy()


class PreprocesadorDataFrame(BaseEstimator, TransformerMixin):
    """
    Preprocesa un DataFrame mediante eliminación de variables con
    exceso de valores nulos, imputación y escalado configurable.

    Las reglas de preprocesamiento se aprenden durante fit() y se
    reutilizan posteriormente en transform().
    """

    def __init__(
        self,
        columnas_numericas: list,
        columnas_categoricas: list,
        columnas_binarias: list,
        columna_objetivo: str,
        umbral_nulos: float = 0.20,
        estrategias_imputacion: dict | None = None,
        metodo_escalado: str = "standard",
        valores_constantes: dict | None = None
    ):
        self.columnas_numericas = columnas_numericas
        self.columnas_categoricas = columnas_categoricas
        self.columnas_binarias = columnas_binarias
        self.columna_objetivo = columna_objetivo
        self.umbral_nulos = umbral_nulos
        self.estrategias_imputacion = estrategias_imputacion
        self.metodo_escalado = metodo_escalado
        self.valores_constantes = valores_constantes

    def fit(self, X: pd.DataFrame, y=None):
        """
        Aprende las reglas de imputación y escalado a partir
        del conjunto de entrenamiento.

        Parameters
        ----------
        X : pd.DataFrame
            Datos de entrenamiento.
        y : optional
            Parámetro reservado para compatibilidad con scikit-learn.

        Returns
        -------
        PreprocesadorDataFrame
            Instancia ajustada del preprocesador.
        """

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X debe ser un DataFrame de pandas.")

        if not 0 < self.umbral_nulos <= 1:
            raise ValueError("umbral_nulos debe ser mayor que 0 y menor o igual a 1.")

        if self.metodo_escalado not in {"standard", "minmax", "robust", "none"}:
            raise ValueError(
                "Método de escalado no válido. "
                "Opciones: standard, minmax, robust, none."
            )

        # Agrupar las variables según su tipo.
        grupos = {
            "numericas": list(self.columnas_numericas),
            "categoricas": list(self.columnas_categoricas),
            "binarias": list(self.columnas_binarias)
        }

        todas_columnas = [
            columna
            for grupo in grupos.values()
            for columna in grupo
        ]

        if len(todas_columnas) != len(set(todas_columnas)):
            raise ValueError(
                "Una variable no puede pertenecer a más de un grupo."
            )

        if self.columna_objetivo in todas_columnas:
            raise ValueError(
                "La variable objetivo no debe incluirse en los grupos de preprocesamiento."
            )

        columnas_faltantes = [
            columna
            for columna in todas_columnas + [self.columna_objetivo]
            if columna not in X.columns
        ]

        if columnas_faltantes:
            raise ValueError(
                f"Columnas no encontradas en los datos: {columnas_faltantes}"
            )

        # Definir estrategias predeterminadas.
        estrategias = self.estrategias_imputacion or {
            "numericas": "median",
            "categoricas": "most_frequent",
            "binarias": "most_frequent"
        }

        valores = self.valores_constantes or {
            "numericas": 0,
            "categoricas": "Sin dato",
            "binarias": 0
        }

        estrategias_validas = {
            "numericas": {"mean", "median", "most_frequent", "constant"},
            "categoricas": {"most_frequent", "constant"},
            "binarias": {"most_frequent", "constant"}
        }

        for grupo, estrategia in estrategias.items():
            if grupo not in estrategias_validas:
                raise ValueError(f"Grupo de imputación no válido: {grupo}")

            if estrategia not in estrategias_validas[grupo]:
                raise ValueError(
                    f"Estrategia '{estrategia}' no válida para {grupo}."
                )

        for grupo in grupos:
            if grupo not in estrategias:
                raise ValueError(
                    f"No se definió una estrategia de imputación para {grupo}."
                )

        self.estrategias_imputacion_ = estrategias
        self.valores_constantes_ = valores

        # Calcular porcentaje de nulos utilizando solo entrenamiento.
        porcentajes_nulos = X[todas_columnas].isnull().mean()

        self.columnas_eliminar_ = porcentajes_nulos[
            porcentajes_nulos >= self.umbral_nulos
        ].index.tolist()

        # Conservar las variables que cumplen el umbral.
        self.columnas_conservar_ = [
            columna
            for columna in todas_columnas
            if columna not in self.columnas_eliminar_
        ]

        self.columnas_por_grupo_ = {
            grupo: [
                columna
                for columna in columnas
                if columna in self.columnas_conservar_
            ]
            for grupo, columnas in grupos.items()
        }

        # Crear y ajustar los imputadores de cada grupo.
        self.imputadores_ = {}

        for grupo, columnas in self.columnas_por_grupo_.items():

            if not columnas:
                continue

            estrategia = self.estrategias_imputacion_[grupo]

            parametros = {"strategy": estrategia}

            if estrategia == "constant":
                parametros["fill_value"] = self.valores_constantes_.get(grupo)

            imputador = SimpleImputer(**parametros)

            imputador.fit(X[columnas])

            self.imputadores_[grupo] = imputador

        # Seleccionar el método de escalado.
        escaladores = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler
        }

        columnas_numericas = self.columnas_por_grupo_["numericas"]

        self.escalador_ = None

        if self.metodo_escalado != "none" and columnas_numericas:

            self.escalador_ = escaladores[self.metodo_escalado]()

            datos_imputados = pd.DataFrame(
                self.imputadores_["numericas"].transform(
                    X[columnas_numericas]
                ),
                columns=columnas_numericas,
                index=X.index
            )


            self.escalador_.fit(datos_imputados)

        # Conservar el orden original de las columnas.
        self.columnas_entrada_ = X.columns.tolist()

        self.columnas_salida_ = [
            columna
            for columna in self.columnas_entrada_
            if columna not in self.columnas_eliminar_
        ]

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica las reglas aprendidas durante fit() a un DataFrame.

        Parameters
        ----------
        X : pd.DataFrame
            Datos que se desean transformar.

        Returns
        -------
        pd.DataFrame
            DataFrame con las variables filtradas, imputadas
            y escaladas según la configuración.
        """

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X debe ser un DataFrame de pandas.")

        if not hasattr(self, "columnas_salida_"):
            raise RuntimeError(
                "El preprocesador debe ajustarse antes de transformar los datos."
            )

        columnas_faltantes = [
            columna
            for columna in self.columnas_entrada_
            if columna not in X.columns
        ]

        if columnas_faltantes:
            raise ValueError(
                f"Faltan columnas requeridas para transformar: {columnas_faltantes}"
            )

        datos = X[self.columnas_salida_].copy()

        # Imputar cada grupo con los valores aprendidos en entrenamiento.
        for grupo, columnas in self.columnas_por_grupo_.items():

            if not columnas:
                continue

            datos[columnas] = self.imputadores_[grupo].transform(
                datos[columnas]
            )

        # Aplicar el escalado a las variables numéricas.
        columnas_numericas = self.columnas_por_grupo_["numericas"]

        if self.escalador_ is not None and columnas_numericas:

            datos[columnas_numericas] = self.escalador_.transform(
                datos[columnas_numericas]
            )

        return datos