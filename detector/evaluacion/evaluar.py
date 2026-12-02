import json
import platform
import time

import joblib
import numpy as np
import sklearn
import torch
import torchaudio
import transformers
from sklearn.metrics import confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from configuracion import (ARCHIVO_DE_MODELO, ARCHIVO_ENTRENAMIENTO, ARCHIVO_RESULTADOS, CARPETA_AUDIOS,
                           CARPETA_CARACTERISTICAS, CARPETA_MODELOS, GMM, GMM_CON_SILENCIO, MLP_CON_SILENCIO, MLP_LFCC,
                           MLP_LPC, MLP_WAVLM, PARTICIONES, RL_WAVLM, TODOS)
from detector.caracteristicas.lfcc import lfcc_con_voz
from detector.caracteristicas.lpc import calcular_lpc
from detector.caracteristicas.senal import cargar_audio
from detector.caracteristicas.wavlm import capas_de_wavlm
from detector.consola import imprimir_una_vez
from detector.datos.manifiesto import columnas_del_manifiesto
from detector.evaluacion.metricas import (calcular_eer, elegir_umbral_y_eer, intervalo_95, replicas_por_hablante,
                                          tasas_de_error)
from detector.modelos.gmm import puntuar_gmm
from detector.modelos.perceptron import puntuar_perceptron, puntuar_perceptron_de_cuadros
from detector.modelos.regresion import puntuar_regresion


def condiciones_de_prueba(d):
    print("Separando la prueba en cuatro condiciones")
    return {
        "Prueba completa": d.prueba,
        "Hablantes y generadores vistos": d.prueba & ~d.hablante_nuevo & ~d.generador_nuevo,
        "Hablantes nuevos": d.prueba & d.hablante_nuevo & ~d.generador_nuevo,
        "Generadores nuevos": d.prueba & ~d.hablante_nuevo & (d.generador_nuevo | (d.etiqueta == 0)),
    }


def evaluar_una_corrida(d, condiciones, puntuaciones):
    imprimir_una_vez("Evaluando: umbral en validación, métricas en prueba")
    umbral, eer_validacion = elegir_umbral_y_eer(d.etiqueta[d.validacion], puntuaciones[d.validacion])
    resultado = {"umbral": umbral, "eer_validacion": eer_validacion, "condiciones": {}, "por_generador": {},
                 "por_frecuencia_real": {}}
    for nombre, mascara in condiciones.items():
        y, s = d.etiqueta[mascara], puntuaciones[mascara]
        far, frr = tasas_de_error(y, s, umbral)
        resultado["condiciones"][nombre] = {
            "reales": int((y == 0).sum()), "sinteticos": int((y == 1).sum()), "hablantes": int(len(set(d.hablante[mascara]))),
            "eer": calcular_eer(y, s), "auc": float(roc_auc_score(y, s)), "exactitud": float(((s >= umbral) == y).mean()),
            "far": far, "frr": frr, "confusion": confusion_matrix(y, (s >= umbral).astype(int)).tolist()}
    reales_de_prueba = d.prueba & (d.etiqueta == 0)
    for g in sorted(set(d.generador[d.prueba])):
        mascara = d.prueba & (d.generador == g)
        acierto = float(((puntuaciones[mascara] >= umbral) == d.etiqueta[mascara]).mean())
        resultado["por_generador"][g] = {"n": int(mascara.sum()), "acierto": acierto}
        if g != "natural":
            juntos = mascara | reales_de_prueba
            resultado["por_generador"][g]["eer"] = calcular_eer(d.etiqueta[juntos], puntuaciones[juntos])
    for f in sorted(set(d.frecuencia_original[reales_de_prueba])):
        mascara = reales_de_prueba & (d.frecuencia_original == f)
        resultado["por_frecuencia_real"][str(f)] = {"n": int(mascara.sum()),
                                                    "acierto": float((puntuaciones[mascara] < umbral).mean())}
    return resultado


def resumir_semillas(condiciones, corridas):
    imprimir_una_vez("Promediando las semillas")
    resumen = {}
    for nombre in condiciones:
        for medida in ("eer", "auc", "exactitud", "far", "frr"):
            valores = [c["condiciones"][nombre][medida] for c in corridas]
            resumen.setdefault(nombre, {})[medida] = float(np.mean(valores))
            resumen[nombre][medida + "_desviacion"] = float(np.std(valores))
    return resumen


def puntuaciones_de_prueba(d, puntuaciones, nombre):
    imprimir_una_vez("Juntando puntuaciones de prueba")
    return [p[d.prueba] for (n, _), p in puntuaciones.items() if n == nombre]


def comparar(d, puntuaciones, replicas, base, nueva):
    print(f"Comparando {base} contra {nueva}")
    y = d.etiqueta[d.prueba]
    b, n = puntuaciones_de_prueba(d, puntuaciones, base), puntuaciones_de_prueba(d, puntuaciones, nueva)
    pares = [(b[k % len(b)], n[k % len(n)]) for k in range(max(len(b), len(n)))]
    diferencias = [100 * (calcular_eer(y, sn) - calcular_eer(y, sb)) for sb, sn in pares]
    intervalo = intervalo_95([100 * np.mean([calcular_eer(y[r], sn[r]) - calcular_eer(y[r], sb[r]) for sb, sn in pares])
                              for r in replicas])
    return {"base": base, "nueva": nueva, "por_semilla_pp": diferencias, "media_pp": float(np.mean(diferencias)),
            "semillas_que_reducen": int(sum(diferencia < 0 for diferencia in diferencias)), "intervalo_pp": intervalo}


def medir_tiempo_de_respuesta(d):
    print("Midiendo tiempo de respuesta por audio (un solo hilo)")
    m = {nombre: joblib.load(CARPETA_MODELOS / f"{archivo}.joblib") for nombre, archivo in ARCHIVO_DE_MODELO.items()}

    def wavlm(modelo, ruta):
        return modelo["escalador"].transform([capas_de_wavlm(cargar_audio(ruta))[modelo["capa"]]])

    respuesta = {
        GMM: lambda r: puntuar_gmm(m[GMM]["gmm"], lfcc_con_voz(cargar_audio(r))),
        MLP_LFCC: lambda r: puntuar_perceptron_de_cuadros(m[MLP_LFCC]["modelo"], lfcc_con_voz(cargar_audio(r))),
        MLP_LPC: lambda r: puntuar_perceptron_de_cuadros(
            m[MLP_LPC]["modelo"], np.hstack([lfcc_con_voz(s := cargar_audio(r)), calcular_lpc(s)])),
        RL_WAVLM: lambda r: puntuar_regresion(m[RL_WAVLM]["regresion"], wavlm(m[RL_WAVLM], r)),
        MLP_WAVLM: lambda r: puntuar_perceptron(m[MLP_WAVLM]["red"], wavlm(m[MLP_WAVLM], r)),
    }
    muestra = [CARPETA_AUDIOS / "test" / a for a in d.archivo[d.prueba][:20]]
    latencia = {}
    with threadpool_limits(1):
        for nombre, funcion in respuesta.items():
            funcion(muestra[0])
            inicio = time.perf_counter()
            for ruta in muestra:
                funcion(ruta)
            latencia[nombre] = (time.perf_counter() - inicio) / len(muestra) * 1000
    return latencia


def describir_datos(d):
    print("Contando audios por partición, generador y frecuencia")
    frecuencias = sorted(set(d.frecuencia_original))
    datos = {}
    for p in PARTICIONES:
        m = d.particion == p
        datos[p] = {"reales": int((d.etiqueta[m] == 0).sum()), "sinteticos": int((d.etiqueta[m] == 1).sum()),
                    "hablantes": sorted(set(d.hablante[m].tolist())),
                    "por_generador": {g: int((d.generador[m] == g).sum()) for g in sorted(set(d.generador[m]))}}
    return {
        "datos": datos, "total": int(len(d.archivo)),
        "frecuencias_por_generador": {g: sorted(set(d.frecuencia_original[d.generador == g].tolist()))
                                      for g in sorted(set(d.generador))},
        "reales_por_frecuencia": {p: {str(f): int(((d.particion == p) & (d.etiqueta == 0) & (d.frecuencia_original == f)).sum())
                                      for f in frecuencias} for p in PARTICIONES},
        "duracion": {"media": float(d.duracion.mean()), "minima": float(d.duracion.min()), "maxima": float(d.duracion.max())},
    }


def evaluar():
    inicio_total = time.time()
    d = columnas_del_manifiesto()
    condiciones = condiciones_de_prueba(d)
    entrenamiento = joblib.load(ARCHIVO_ENTRENAMIENTO)
    puntuaciones = entrenamiento["puntuaciones"]

    print("1. Calculando métricas de cada detector")
    resultados = {}
    for nombre in TODOS:
        corridas = [dict(semilla=s, **evaluar_una_corrida(d, condiciones, p)) for (n, s), p in puntuaciones.items() if n == nombre]
        resultados[nombre] = {"corridas": corridas, "resumen": resumir_semillas(condiciones, corridas)}
        completa = resultados[nombre]["resumen"]["Prueba completa"]
        print(f"{nombre:<25} EER prueba completa {100 * completa['eer']:.2f} %   AUC {completa['auc']:.3f}", flush=True)

    print("2. Intervalos del 95 % remuestreando hablantes")
    y_prueba = d.etiqueta[d.prueba]
    replicas = replicas_por_hablante(y_prueba, d.hablante[d.prueba])
    for nombre in TODOS:
        corridas = puntuaciones_de_prueba(d, puntuaciones, nombre)
        resultados[nombre]["intervalo_eer"] = intervalo_95(
            [np.mean([calcular_eer(y_prueba[r], s[r]) for s in corridas]) for r in replicas])

    print("3. Comparando detectores")
    comparaciones = {"H1": comparar(d, puntuaciones, replicas, RL_WAVLM, MLP_WAVLM),
                     "H2": comparar(d, puntuaciones, replicas, MLP_LFCC, MLP_LPC),
                     "GMM frente a MLP acústico": comparar(d, puntuaciones, replicas, GMM, MLP_LFCC),
                     "Quitar el silencio en el GMM": comparar(d, puntuaciones, replicas, GMM_CON_SILENCIO, GMM),
                     "Quitar el silencio en el MLP": comparar(d, puntuaciones, replicas, MLP_CON_SILENCIO, MLP_LFCC)}
    for clave, c in comparaciones.items():
        print(f"{clave}: {c['media_pp']:+.2f} pp, intervalo {c['intervalo_pp'][0]:+.2f} a {c['intervalo_pp'][1]:+.2f}")

    print("4. Midiendo tiempo de respuesta")
    latencia = medir_tiempo_de_respuesta(d)

    print("5. Guardando resultados")
    caracteristicas = {p: np.load(CARPETA_CARACTERISTICAS / f"{p}.npz", allow_pickle=True) for p in PARTICIONES}
    resultados_finales = {
        **describir_datos(d),
        "eer_validacion_por_capa": entrenamiento["eer_por_capa"], "capa_elegida": entrenamiento["capa_elegida"],
        "configuraciones": resultados, "comparaciones": comparaciones, "epocas": entrenamiento["epocas"],
        "costos": {"extraccion_s": {"WavLM": float(sum(caracteristicas[p]["segundos_wavlm"] for p in PARTICIONES)),
                                    "LFCC y LPC": float(sum(caracteristicas[p]["segundos_acusticas"] for p in PARTICIONES))},
                   "ajuste_s": entrenamiento["segundos_de_ajuste"], "latencia_ms": latencia},
        "entorno": {"python": platform.python_version(), "torch": torch.__version__, "torchaudio": torchaudio.__version__,
                    "transformers": transformers.__version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__},
    }
    ARCHIVO_RESULTADOS.write_text(json.dumps(resultados_finales, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resultados guardados en {ARCHIVO_RESULTADOS.name} ({time.time() - inicio_total:.0f} s)")
