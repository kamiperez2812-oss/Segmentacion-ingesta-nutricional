
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
import logging


PALETA_CLUSTERS = px.colors.qualitative.Safe
logger = logging.getLogger(__name__)

def _aplicar_estilo(fig, titulo: str, altura: int = 550) -> go.Figure:
    """
    Aplica un formato visual uniforme a las gráficas del proyecto.

    Parameters
    ----------
    fig : go.Figure
        Figura de Plotly que se desea personalizar.

    titulo : str
        Título principal de la visualización.

    altura : int, default=550
        Altura de la figura en píxeles.

    Returns
    -------
    go.Figure
        Figura con el formato visual aplicado.
    """

    fig.update_layout(
        title={
            "text": titulo,
            "x": 0.03,
            "xanchor": "left",
            "font": {"size": 21}
        },
        template="plotly_white",
        font={
            "family": "Arial",
            "size": 12,
            "color": "#344054"
        },
        height=altura,
        margin=dict(l=55, r=35, t=90, b=55),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=12
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="#EAECF0",
        zeroline=False
    )

    return fig


def _preparar_datos_clusters(datos: pd.DataFrame,etiquetas) -> pd.DataFrame:
    """
    Combina los datos originales con las etiquetas de cluster.

    Parameters
    ----------
    datos : pd.DataFrame
        Dataset con las observaciones y variables nutricionales.

    etiquetas : array-like
        Etiquetas asignadas por el modelo de clustering.

    Returns
    -------
    pd.DataFrame
        Dataset con una columna adicional llamada cluster.

    Raises
    ------
    ValueError
        Si la cantidad de etiquetas no coincide con las
        observaciones o si los datos ya contienen una columna
        llamada cluster.
    """

    if "cluster" in datos.columns:
        raise ValueError(
            "Los datos ya contienen una columna llamada 'cluster'."
        )

    etiquetas = np.asarray(etiquetas)

    if len(datos) != len(etiquetas):
        raise ValueError(
            "La cantidad de etiquetas debe coincidir "
            "con la cantidad de observaciones."
        )

    datos_grafica = datos.reset_index(drop=True).copy()
    datos_grafica["cluster"] = etiquetas.astype(str)

    return datos_grafica


def graficar_distribucion_clusters(etiquetas, titulo: str = "Distribución de los segmentos nutricionales") -> go.Figure:
    """
    Genera un gráfico de dona para visualizar la proporción
    de observaciones pertenecientes a cada cluster.

    Parameters
    ----------
    etiquetas : array-like
        Etiquetas de cluster asignadas a las observaciones.

    titulo : str, default="Distribución de los segmentos nutricionales"
        Título de la visualización.

    Returns
    -------
    go.Figure
        Gráfico interactivo de dona con cantidades y porcentajes.
    """

    distribucion = (
        pd.Series(np.asarray(etiquetas))
        .value_counts()
        .sort_index()
    )

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[f"Cluster {i}" for i in distribucion.index],
                values=distribucion.values,
                hole=0.68,
                textinfo="percent",
                textposition="outside",
                marker=dict(
                    colors=PALETA_CLUSTERS,
                    line=dict(color="white", width=3)
                ),
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Observaciones: %{value:,}<br>"
                    "Participación: %{percent}"
                    "<extra></extra>"
                ),
                sort=False
            )
        ]
    )

    fig.add_annotation(
        text=f"<b>{distribucion.sum():,}</b><br><sup>Observaciones</sup>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=19, color="#344054")
    )

    fig = _aplicar_estilo(fig, titulo, 500)

    fig.update_layout(
        showlegend=True,
        legend_title_text="Segmentos"
    )

    return fig


def graficar_perfiles_clusters(datos: pd.DataFrame,etiquetas,columnas: list[str] | None = None,titulo: str = "Perfil nutricional de los segmentos") -> go.Figure:
    """
    Genera un mapa de calor que permite identificar las
    características nutricionales de cada cluster.

    Los valores se expresan como desviaciones estándar
    respecto al promedio global de cada variable. Esto
    facilita comparar variables con escalas diferentes.

    Parameters
    ----------
    datos : pd.DataFrame
        Datos originales con las variables nutricionales,
        expresadas en sus unidades originales.

    etiquetas : array-like
        Etiquetas de cluster asignadas a cada observación.

    columnas : list[str] | None, default=None
        Variables nutricionales que se desean analizar.
        Si no se especifican, se utilizan todas las
        columnas numéricas disponibles.

    titulo : str, default="Perfil nutricional de los segmentos"
        Título de la visualización.

    Returns
    -------
    go.Figure
        Mapa de calor con los perfiles nutricionales
        de cada cluster.
    """

    datos_grafica = _preparar_datos_clusters(datos, etiquetas)

    if columnas is None:
        columnas = datos.select_dtypes(
            include="number"
        ).columns.tolist()

    columnas = [
        columna for columna in columnas
        if columna in datos_grafica.columns
    ]

    if not columnas:
        raise ValueError(
            "No hay variables numéricas disponibles para visualizar."
        )

    # Promedios por cluster y promedio global.
    perfiles = (
        datos_grafica
        .groupby("cluster")[columnas]
        .mean()
    )

    promedio_global = datos[columnas].mean()
    desviacion_global = datos[columnas].std().replace(0, np.nan)

    # Estandarización para comparar perfiles.
    perfiles_estandarizados = (
        perfiles - promedio_global
    ) / desviacion_global

    perfiles_estandarizados = perfiles_estandarizados.fillna(0)

    fig = go.Figure(
        data=go.Heatmap(
            z=perfiles_estandarizados.values,
            x=columnas,
            y=perfiles.index,
            customdata=perfiles.values,
            colorscale="RdBu_r",
            zmid=0,
            colorbar=dict(
                title="Desviaciones<br>estándar"
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Variable: %{x}<br>"
                "Promedio original: %{customdata:.2f}<br>"
                "Diferencia estandarizada: %{z:.2f}"
                "<extra></extra>"
            )
        )
    )

    fig = _aplicar_estilo(fig, titulo, 550)

    fig.update_layout(
        xaxis_title="Variables nutricionales",
        yaxis_title="Segmentos",
        xaxis=dict(tickangle=-35)
    )

    return fig



def graficar_boxplots_clusters(datos: pd.DataFrame,etiquetas,columnas: list[str] | None = None,titulo: str = "Distribución nutricional por segmento") -> go.Figure:
    """
    Genera gráficos de violín con diagramas de caja para
    comparar la distribución de las variables nutricionales
    entre los diferentes clusters.

    Parameters
    ----------
    datos : pd.DataFrame
        Datos originales con las variables nutricionales.

    etiquetas : array-like
        Etiquetas de cluster asignadas a cada observación.

    columnas : list[str] | None, default=None
        Variables numéricas que se desean visualizar.
        Si no se especifican, se utilizan todas las disponibles.

    titulo : str, default="Distribución nutricional por segmento"
        Título de la visualización.

    Returns
    -------
    go.Figure
        Figura interactiva con las distribuciones nutricionales
        de los clusters.
    """

    datos_grafica = _preparar_datos_clusters(datos, etiquetas)

    if columnas is None:
        columnas = datos.select_dtypes(
            include="number"
        ).columns.tolist()

    columnas = [
        columna for columna in columnas
        if columna in datos_grafica.columns
    ]

    if not columnas:
        raise ValueError(
            "No hay variables numéricas disponibles para visualizar."
        )

    datos_largos = datos_grafica.melt(
        id_vars="cluster",
        value_vars=columnas,
        var_name="variable",
        value_name="valor"
    )

    fig = px.violin(
        datos_largos,
        x="cluster",
        y="valor",
        color="cluster",
        facet_col="variable",
        facet_col_wrap=2,
        box=True,
        points=False,
        color_discrete_sequence=PALETA_CLUSTERS,
        category_orders={
            "cluster": sorted(datos_grafica["cluster"].unique())
        },
        hover_data={
            "cluster": True,
            "variable": True,
            "valor": ":.2f"
        }
    )

    fig.update_yaxes(matches=None)

    fig.update_layout(
        title=titulo,
        template="plotly_white",
        height=max(650, 300 * ((len(columnas) + 1) // 2)),
        margin=dict(l=55, r=35, t=100, b=55),
        showlegend=False
    )

    fig.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.split("=")[-1]
        )
    )

    fig.update_xaxes(title="Cluster")
    fig.update_yaxes(title="Valor nutricional")

    return fig


def graficar_pca_clusters(datos: pd.DataFrame,etiquetas, titulo: str = "Distribución de segmentos mediante PCA") -> go.Figure:
    """
    Representa los clusters en dos dimensiones utilizando
    Análisis de Componentes Principales (PCA).

    La reducción de dimensionalidad se utiliza únicamente
    para visualización y no modifica los resultados del
    modelo de clustering.

    Parameters
    ----------
    datos : pd.DataFrame
        Datos numéricos estandarizados utilizados en clustering.

    etiquetas : array-like
        Etiquetas de cluster asignadas a cada observación.

    titulo : str, default="Distribución de segmentos mediante PCA"
        Título de la visualización.

    Returns
    -------
    go.Figure
        Gráfico de dispersión interactivo con los clusters
        proyectados en dos componentes principales.
    """

    etiquetas = np.asarray(etiquetas)

    if len(datos) != len(etiquetas):
        raise ValueError(
            "La cantidad de etiquetas debe coincidir "
            "con la cantidad de observaciones."
        )

    if datos.shape[1] < 2:
        raise ValueError(
            "Se necesitan al menos dos variables para aplicar PCA."
        )

    pca = PCA(n_components=2)

    componentes = pca.fit_transform(datos)

    datos_pca = pd.DataFrame(
        componentes,
        columns=["Componente 1", "Componente 2"]
    )

    datos_pca["cluster"] = etiquetas.astype(str)

    varianza = pca.explained_variance_ratio_ * 100

    fig = px.scatter(
        datos_pca,
        x="Componente 1",
        y="Componente 2",
        color="cluster",
        color_discrete_sequence=PALETA_CLUSTERS,
        opacity=0.72,
        hover_data={
            "cluster": True,
            "Componente 1": ":.2f",
            "Componente 2": ":.2f"
        },
        labels={
            "cluster": "Segmento",
            "Componente 1": f"Componente 1 ({varianza[0]:.1f}%)",
            "Componente 2": f"Componente 2 ({varianza[1]:.1f}%)"
        }
    )

    fig = _aplicar_estilo(fig, titulo, 650)

    fig.update_traces(
        marker=dict(
            size=7,
            line=dict(width=0.5, color="white")
        )
    )

    fig.update_layout(
        legend_title_text="Segmentos"
    )

    return fig


def graficar_comparacion_metricas(comparacion: pd.DataFrame) -> go.Figure:
    """
    Genera una visualización comparativa de las métricas
    internas de los modelos de clustering.

    Cada métrica utiliza su propia escala para evitar
    comparaciones visuales engañosas.

    Parameters
    ----------
    comparacion : pd.DataFrame
        Tabla comparativa generada mediante comparar_modelos().
        Debe contener las columnas modelo, silhouette,
        davies_bouldin y calinski_harabasz.

    Returns
    -------
    go.Figure
        Figura con gráficos comparativos de las tres métricas.
    """

    metricas = [
        ("silhouette", "Silhouette Score", "Mayor es mejor"),
        ("davies_bouldin", "Davies-Bouldin", "Menor es mejor"),
        ("calinski_harabasz", "Calinski-Harabasz", "Mayor es mejor")
    ]

    metricas_disponibles = [
        metrica for metrica in metricas
        if metrica[0] in comparacion.columns
    ]

    if comparacion.empty or not metricas_disponibles:
        raise ValueError(
            "No hay resultados suficientes para comparar los modelos."
        )

    fig = make_subplots(
        rows=1,
        cols=len(metricas_disponibles),
        subplot_titles=[
            f"{nombre}<br><sup>{criterio}</sup>"
            for _, nombre, criterio in metricas_disponibles
        ],
        horizontal_spacing=0.12
    )

    for posicion, (metrica, _, _) in enumerate(
        metricas_disponibles,
        start=1
    ):

        fig.add_trace(
            go.Bar(
                x=comparacion["modelo"],
                y=comparacion[metrica],
                marker_color=PALETA_CLUSTERS[:len(comparacion)],
                text=comparacion[metrica].round(3),
                textposition="outside",
                name=metrica,
                showlegend=False,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Valor: %{y:.4f}"
                    "<extra></extra>"
                )
            ),
            row=1,
            col=posicion
        )

    fig.update_layout(
        template="plotly_white",
        title={
            "text": "Comparación del desempeño de los modelos",
            "x": 0.03,
            "xanchor": "left"
        },
        height=500,
        margin=dict(l=40, r=35, t=120, b=70)
    )

    fig.update_yaxes(
        gridcolor="#EAECF0",
        rangemode="tozero"
    )

    return fig
