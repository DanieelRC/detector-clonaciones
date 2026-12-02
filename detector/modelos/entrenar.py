import csv
import time

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from configuracion import (ARCHIVO_DE_MODELO, ARCHIVO_ENTRENAMIENTO, ARCHIVO_PUNTUACIONES, CARPETA_CARACTERISTICAS,
                           CARPETA_MODELOS, CONTROL, GMM, GMM_CON_SILENCIO, MLP_CON_SILENCIO, MLP_LFCC, MLP_LPC,
                           MLP_WAVLM, PARTICIONES, RL_WAVLM, SEMILLAS_PERCEPTRON)
from detector.consola import imprimir_una_vez
from detector.datos.manifiesto import columnas_del_manifiesto
from detector.evaluacion.metricas import calcular_eer, elegir_umbral_y_eer
from detector.modelos.gmm import entrenar_gmm, puntuar_gmm
from detector.modelos.perceptron import (entrenar_perceptron, entrenar_perceptron_de_cuadros, puntuar_perceptron,
                                         puntuar_perceptron_de_cuadros)
from detector.modelos.regresion import entrenar_regresion, puntuar_regresion


def cargar_datos():
    print("Cargando manifiesto y características")
    d = columnas_del_manifiesto()
    caracteristicas = {p: np.load(CARPETA_CARACTERISTICAS / f"{p}.npz", allow_pickle=True) for p in PARTICIONES}
    for p in PARTICIONES:
        assert list(caracteristicas[p]["archivos"]) == list(d.archivo[d.particion == p])

    def unir(nombre):
        return np.concatenate([caracteristicas[p][nombre] for p in PARTICIONES])

    d.wavlm_por_capa = unir("wavlm")
    d.cuadros_lfcc_con_silencio = list(unir("lfcc"))
    d.cuadros_lfcc = [c[voz] for c, voz in zip(d.cuadros_lfcc_con_silencio, unir("voz"))]
    d.cuadros_lfcc_lpc = [np.hstack([a, b]) for a, b in zip(d.cuadros_lfcc, unir("lpc"))]
    d.silencio = unir("silencio")
    return d


def solo(lista, mascara):
    imprimir_una_vez("Filtrando audios por partición")
    return [lista[i] for i in np.flatnonzero(mascara)]


def normalizar(d, X):
    print("Normalizando con media y desviación de entrenamiento")
    escalador = StandardScaler().fit(X[d.entrenamiento])
    return escalador.transform(X).astype(np.float32), escalador


def puntuar_cada_audio(d, funcion, cuadros_por_audio):
    print("Puntuando audios de validación y prueba")
    return np.array([np.nan if d.entrenamiento[i] else funcion(c) for i, c in enumerate(cuadros_por_audio)])


def umbral_de_validacion(d, puntuaciones):
    imprimir_una_vez("Eligiendo el umbral de cada detector en validación")
    return elegir_umbral_y_eer(d.etiqueta[d.validacion], puntuaciones[d.validacion])[0]


def elegir_capa_de_wavlm(d):
    print("1. Eligiendo la capa de WavLM")
    eer_por_capa = []
    for capa in range(d.wavlm_por_capa.shape[1]):
        X, _ = normalizar(d, d.wavlm_por_capa[:, capa].astype(np.float32))
        modelo = entrenar_regresion(X[d.entrenamiento], d.etiqueta[d.entrenamiento])
        eer_por_capa.append(calcular_eer(d.etiqueta[d.validacion], puntuar_regresion(modelo, X[d.validacion])))
        print(f"Capa {capa:2d}: EER de validación {100 * eer_por_capa[-1]:.2f} %", flush=True)
    mejor_capa = int(np.argmin(eer_por_capa))
    print(f"Capa elegida: {mejor_capa}")
    return mejor_capa, eer_por_capa


def entrenar_lfcc_gmm(d, cuadros):
    print("Entrenando y puntuando LFCC + GMM")
    inicio = time.time()
    gmm = entrenar_gmm(solo(cuadros, d.entrenamiento), d.etiqueta[d.entrenamiento])
    segundos = time.time() - inicio
    with threadpool_limits(1):
        puntuaciones = puntuar_cada_audio(d, lambda c: puntuar_gmm(gmm, c), cuadros)
    return gmm, puntuaciones, segundos


def entrenar_mlp_de_cuadros(d, cuadros, semilla):
    print(f"Entrenando y puntuando MLP acústico, semilla {semilla}")
    modelo, epoca = entrenar_perceptron_de_cuadros(solo(cuadros, d.entrenamiento), d.etiqueta[d.entrenamiento],
                                                   solo(cuadros, d.validacion), d.etiqueta[d.validacion], semilla)
    return modelo, epoca, puntuar_cada_audio(d, lambda c: puntuar_perceptron_de_cuadros(modelo, c), cuadros)


def entrenar_control(d):
    print("6. Entrenando el control: duración, silencio y frecuencia original")
    frecuencias = sorted(set(d.frecuencia_original))
    X = np.column_stack([d.duracion, d.silencio] + [(d.frecuencia_original == f).astype(float) for f in frecuencias])
    X, _ = normalizar(d, X)
    return puntuar_regresion(entrenar_regresion(X[d.entrenamiento], d.etiqueta[d.entrenamiento]), X)


def guardar_puntuaciones(d, puntuaciones):
    print(f"Guardando {ARCHIVO_PUNTUACIONES.name}")
    with open(ARCHIVO_PUNTUACIONES, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(["archivo", "particion", "etiqueta", "configuracion", "semilla", "puntuacion"])
        for (nombre, semilla), p in puntuaciones.items():
            for i in np.flatnonzero(~d.entrenamiento):
                escritor.writerow([d.archivo[i], d.particion[i], d.etiqueta[i], nombre, semilla, f"{p[i]:.8g}"])


def entrenar():
    inicio_total = time.time()
    d = cargar_datos()
    puntuaciones, segundos_de_ajuste, epocas, redes = {}, {}, {}, {}

    mejor_capa, eer_por_capa = elegir_capa_de_wavlm(d)
    X_wavlm, escalador_wavlm = normalizar(d, d.wavlm_por_capa[:, mejor_capa].astype(np.float32))

    print("2. Entrenando LFCC + GMM")
    gmm, puntuaciones[(GMM, "")], segundos_de_ajuste[GMM] = entrenar_lfcc_gmm(d, d.cuadros_lfcc)

    print("3. Entrenando WavLM + RL")
    inicio = time.time()
    regresion = entrenar_regresion(X_wavlm[d.entrenamiento], d.etiqueta[d.entrenamiento])
    segundos_de_ajuste[RL_WAVLM] = time.time() - inicio
    puntuaciones[(RL_WAVLM, "")] = puntuar_regresion(regresion, X_wavlm)

    print("4. Entrenando los MLP (5 semillas)")
    for nombre, cuadros in [(MLP_LFCC, d.cuadros_lfcc), (MLP_LPC, d.cuadros_lfcc_lpc)]:
        inicio = time.time()
        for semilla in SEMILLAS_PERCEPTRON:
            modelo, epoca, puntuaciones[(nombre, str(semilla))] = entrenar_mlp_de_cuadros(d, cuadros, semilla)
            redes[(nombre, semilla)], epocas[f"{nombre} | {semilla}"] = modelo, epoca
            print(f"  {nombre}, semilla {semilla}: mejor época {epoca}", flush=True)
        segundos_de_ajuste[nombre] = (time.time() - inicio) / len(SEMILLAS_PERCEPTRON)
    inicio = time.time()
    for semilla in SEMILLAS_PERCEPTRON:
        red, epoca = entrenar_perceptron(X_wavlm[d.entrenamiento], d.etiqueta[d.entrenamiento],
                                         X_wavlm[d.validacion], d.etiqueta[d.validacion], semilla)
        redes[(MLP_WAVLM, semilla)], epocas[f"{MLP_WAVLM} | {semilla}"] = red, epoca
        puntuaciones[(MLP_WAVLM, str(semilla))] = puntuar_perceptron(red, X_wavlm)
    segundos_de_ajuste[MLP_WAVLM] = (time.time() - inicio) / len(SEMILLAS_PERCEPTRON)

    print("5. Entrenando modelos acústicos que también ven el silencio")
    _, puntuaciones[(GMM_CON_SILENCIO, "")], _ = entrenar_lfcc_gmm(d, d.cuadros_lfcc_con_silencio)
    for semilla in SEMILLAS_PERCEPTRON:
        _, _, puntuaciones[(MLP_CON_SILENCIO, str(semilla))] = entrenar_mlp_de_cuadros(d, d.cuadros_lfcc_con_silencio, semilla)

    puntuaciones[(CONTROL, "")] = entrenar_control(d)

    print("7. Guardando modelos con su umbral de validación")
    def umbral(nombre):
        return umbral_de_validacion(d, puntuaciones[(nombre, "0" if (nombre, "0") in puntuaciones else "")])

    detectores = {
        GMM: {"gmm": gmm},
        MLP_LFCC: {"modelo": redes[(MLP_LFCC, 0)]},
        MLP_LPC: {"modelo": redes[(MLP_LPC, 0)]},
        RL_WAVLM: {"capa": mejor_capa, "escalador": escalador_wavlm, "regresion": regresion},
        MLP_WAVLM: {"capa": mejor_capa, "escalador": escalador_wavlm, "red": redes[(MLP_WAVLM, 0)]},
    }
    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    for nombre, contenido in detectores.items():
        joblib.dump({"nombre": nombre, **contenido, "umbral": umbral(nombre)},
                    CARPETA_MODELOS / f"{ARCHIVO_DE_MODELO[nombre]}.joblib")

    guardar_puntuaciones(d, puntuaciones)
    joblib.dump({"puntuaciones": puntuaciones, "segundos_de_ajuste": segundos_de_ajuste, "epocas": epocas,
                 "eer_por_capa": eer_por_capa, "capa_elegida": mejor_capa}, ARCHIVO_ENTRENAMIENTO)
    print(f"Entrenamiento listo ({time.time() - inicio_total:.0f} s)")
