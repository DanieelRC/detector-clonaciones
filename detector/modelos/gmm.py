import numpy as np
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from configuracion import COMPONENTES_GMM, CUADROS_POR_CLASE, SEMILLA
from detector.consola import imprimir_una_vez
from detector.modelos.cuadros import muestrear_cuadros


def entrenar_gmm(cuadros_por_audio, etiquetas):
    print(f"Entrenando GMM real y GMM sintético ({COMPONENTES_GMM} componentes)")
    X, y = muestrear_cuadros(cuadros_por_audio, etiquetas, CUADROS_POR_CLASE)
    with threadpool_limits(1):
        return {clase: GaussianMixture(COMPONENTES_GMM, covariance_type="diag", max_iter=200, random_state=SEMILLA).fit(X[y == clase])
                for clase in (0, 1)}


def puntuar_gmm(modelos, cuadros):
    imprimir_una_vez("Puntuando con GMM: sintético menos real")
    cuadros = cuadros.astype(np.float32)
    return modelos[1].score(cuadros) - modelos[0].score(cuadros)
