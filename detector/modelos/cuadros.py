import numpy as np

from configuracion import SEMILLA


def muestrear_cuadros(cuadros_por_audio, etiquetas, por_clase, semilla=SEMILLA):
    print(f"Tomando hasta {por_clase} ventanas por clase")
    azar = np.random.default_rng(semilla)
    X, y = [], []
    for clase in (0, 1):
        cuadros = np.concatenate([c for c, e in zip(cuadros_por_audio, etiquetas) if e == clase]).astype(np.float32)
        X.append(cuadros[azar.choice(len(cuadros), min(len(cuadros), por_clase), replace=False)])
        y.append(np.full(len(X[-1]), clase))
    return np.concatenate(X), np.concatenate(y)
