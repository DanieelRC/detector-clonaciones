import numpy as np

from configuracion import REPLICAS_BOOTSTRAP, SEMILLA
from detector.consola import imprimir_una_vez


def tasas_de_error(etiquetas, puntuaciones, umbral):
    imprimir_una_vez("Calculando FAR y FRR con un umbral")
    sinteticas, reales = puntuaciones[etiquetas == 1], puntuaciones[etiquetas == 0]
    return float((sinteticas < umbral).mean()), float((reales >= umbral).mean())


def elegir_umbral_y_eer(etiquetas, puntuaciones):
    imprimir_una_vez("Buscando el umbral donde FAR y FRR se igualan")
    etiquetas, puntuaciones = np.asarray(etiquetas), np.asarray(puntuaciones, dtype=float)
    candidatos = np.append(np.unique(puntuaciones), np.inf)
    sinteticas, reales = np.sort(puntuaciones[etiquetas == 1]), np.sort(puntuaciones[etiquetas == 0])
    far = np.searchsorted(sinteticas, candidatos, side="left") / len(sinteticas)
    frr = 1 - np.searchsorted(reales, candidatos, side="left") / len(reales)
    mejor = np.lexsort((far, np.abs(far - frr)))[0]
    return float(candidatos[mejor]), float((far[mejor] + frr[mejor]) / 2)


def calcular_eer(etiquetas, puntuaciones):
    imprimir_una_vez("Calculando la EER")
    return elegir_umbral_y_eer(etiquetas, puntuaciones)[1]


def replicas_por_hablante(etiquetas, hablantes):
    print(f"Creando {REPLICAS_BOOTSTRAP} réplicas por hablante")
    generador = np.random.default_rng(SEMILLA)
    audios_de = {h: np.flatnonzero(hablantes == h) for h in np.unique(hablantes)}
    lista = list(audios_de)
    replicas = []
    while len(replicas) < REPLICAS_BOOTSTRAP:
        elegidos = generador.choice(lista, len(lista), replace=True)
        indices = np.concatenate([audios_de[h] for h in elegidos])
        if len(set(etiquetas[indices])) == 2:
            replicas.append(indices)
    return replicas


def intervalo_95(valores):
    imprimir_una_vez("Calculando intervalos del 95 %")
    return [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))]
