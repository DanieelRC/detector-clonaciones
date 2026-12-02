import os
import random
import subprocess
import sys
import tkinter as tk
from tkinter import ttk

import joblib
import numpy as np

from configuracion import (ARCHIVO_DE_MODELO, CARPETA_AUDIOS, CARPETA_MODELOS, GMM, MLP_LFCC, MLP_LPC, MLP_WAVLM,
                           RL_WAVLM)
from detector.caracteristicas.lfcc import lfcc_con_voz
from detector.caracteristicas.lpc import calcular_lpc
from detector.caracteristicas.senal import cargar_audio
from detector.caracteristicas.wavlm import capas_de_wavlm
from detector.datos.manifiesto import leer_manifiesto
from detector.modelos.gmm import puntuar_gmm
from detector.modelos.perceptron import puntuar_perceptron, puntuar_perceptron_de_cuadros
from detector.modelos.regresion import puntuar_regresion

modelos = {}
audios_de_prueba = []


def cargar_modelos_y_audios():
    print("Cargando los cinco detectores y los audios de prueba")
    for nombre, archivo in ARCHIVO_DE_MODELO.items():
        modelos[nombre] = joblib.load(CARPETA_MODELOS / f"{archivo}.joblib")
    audios_de_prueba[:] = leer_manifiesto("test")


def puntuar_con_cada_modelo(ruta):
    print("Calculando LFCC, LPC y WavLM del audio")
    senal = cargar_audio(ruta)
    lfcc = lfcc_con_voz(senal)
    lfcc_y_lpc = np.hstack([lfcc, calcular_lpc(senal)])
    capas = capas_de_wavlm(senal)

    def representacion_wavlm(modelo):
        print(f"Tomando la capa {modelo['capa']} de WavLM")
        return modelo["escalador"].transform([capas[modelo["capa"]]])

    return {
        GMM: puntuar_gmm(modelos[GMM]["gmm"], lfcc),
        MLP_LFCC: puntuar_perceptron_de_cuadros(modelos[MLP_LFCC]["modelo"], lfcc),
        MLP_LPC: puntuar_perceptron_de_cuadros(modelos[MLP_LPC]["modelo"], lfcc_y_lpc),
        RL_WAVLM: puntuar_regresion(modelos[RL_WAVLM]["regresion"], representacion_wavlm(modelos[RL_WAVLM]))[0],
        MLP_WAVLM: puntuar_perceptron(modelos[MLP_WAVLM]["red"], representacion_wavlm(modelos[MLP_WAVLM]))[0],
    }


def votar(ruta):
    print(f"Votación de los cinco detectores: {ruta.name}")
    votos = []
    for nombre, puntuacion in puntuar_con_cada_modelo(ruta).items():
        modelo = modelos[nombre]
        votos.append({"detector": nombre, "puntuacion": float(puntuacion), "umbral": modelo["umbral"],
                      "dice_clonada": puntuacion >= modelo["umbral"]})
    votos_clonada = sum(v["dice_clonada"] for v in votos)
    return votos, votos_clonada, votos_clonada > len(votos) / 2


def elegir_audio_al_azar():
    print("Eligiendo un audio de prueba al azar")
    audio = random.choice(audios_de_prueba)
    return CARPETA_AUDIOS / "test" / audio["archivo"], audio


def descripcion(audio):
    print("Buscando la respuesta correcta")
    origen = "voz real" if audio["etiqueta"] == "0" else f"voz clonada con {audio['generador']}"
    extra = []
    if audio["hablante_nuevo"] == "1":
        extra.append("hablante nuevo")
    if audio["generador_nuevo"] == "1":
        extra.append("generador nuevo")
    return f"Respuesta correcta: {origen}" + (f" ({', '.join(extra)})" if extra else "")


def escuchar(ruta):
    print(f"Reproduciendo {ruta}")
    if sys.platform == "win32":
        os.startfile(ruta)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(ruta)])


def abrir_ventana():
    print("Abriendo la ventana")
    cargar_modelos_y_audios()
    ventana = tk.Tk()
    ventana.title("Detector de voces clonadas")
    ventana.configure(padx=24, pady=20, bg="white")
    ventana.resizable(False, False)
    estilo = ttk.Style()
    estilo.configure("Treeview", font=("Segoe UI", 11), rowheight=28)
    estilo.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"))
    actual = {"ruta": None}

    tk.Label(ventana, text="Detector de voces clonadas", font=("Segoe UI", 18, "bold"), bg="white", fg="#0B2E3C").pack(anchor="w")
    tk.Label(ventana, text="Elige un audio de prueba al azar y escucha qué opinan los cinco detectores.",
             font=("Segoe UI", 11), bg="white", fg="#5F6273").pack(anchor="w", pady=(0, 14))

    botones = tk.Frame(ventana, bg="white")
    botones.pack(anchor="w")
    archivo = tk.Label(ventana, text="Ningún audio elegido", font=("Segoe UI", 11), bg="white", fg="#3D405B")
    verdad = tk.Label(ventana, text="", font=("Segoe UI", 11), bg="white", fg="#5F6273")
    tabla = ttk.Treeview(ventana, columns=("puntuacion", "umbral", "voto"), height=5)
    tabla.heading("#0", text="Detector"); tabla.column("#0", width=200)
    for columna, titulo, ancho in [("puntuacion", "Puntuación", 120), ("umbral", "Umbral", 120), ("voto", "Voto", 140)]:
        tabla.heading(columna, text=titulo); tabla.column(columna, width=ancho, anchor="center")
    veredicto = tk.Label(ventana, text="", font=("Segoe UI", 16, "bold"), bg="white")

    def analizar_audio_al_azar():
        print("Botón pulsado: analizar audio al azar")
        ruta, audio = elegir_audio_al_azar()
        actual["ruta"] = ruta
        archivo.config(text=f"Audio: {ruta.name}")
        verdad.config(text="")
        veredicto.config(text="Analizando...", fg="#5F6273")
        tabla.delete(*tabla.get_children())
        ventana.config(cursor="watch"); ventana.update()
        votos, votos_clonada, es_clonada = votar(ruta)
        for v in votos:
            tabla.insert("", "end", text=v["detector"],
                         values=(f"{v['puntuacion']:.3f}", f"{v['umbral']:.3f}", "clonada" if v["dice_clonada"] else "real"))
        acierto = es_clonada == (audio["etiqueta"] == "1")
        veredicto.config(text=f"{'VOZ CLONADA' if es_clonada else 'VOZ REAL'}  ·  {votos_clonada} de {len(votos)} votos dicen clonada",
                         fg="#E4572E" if es_clonada else "#5B9A8B")
        verdad.config(text=f"{descripcion(audio)}  ·  la votación {'acertó' if acierto else 'se equivocó'}")
        ventana.config(cursor="")

    tk.Button(botones, text="Elegir audio de prueba al azar", font=("Segoe UI", 11, "bold"), bg="#0E4D64", fg="white",
              relief="flat", padx=14, pady=6, command=analizar_audio_al_azar).pack(side="left")
    tk.Button(botones, text="Escuchar", font=("Segoe UI", 11), relief="flat", bg="#E6E7EC", padx=14, pady=6,
              command=lambda: actual["ruta"] and escuchar(actual["ruta"])).pack(side="left", padx=10)
    archivo.pack(anchor="w", pady=(16, 6))
    tabla.pack(anchor="w")
    veredicto.pack(anchor="w", pady=(14, 2))
    verdad.pack(anchor="w")
    ventana.mainloop()


def analizar_en_consola():
    cargar_modelos_y_audios()
    ruta, audio = elegir_audio_al_azar()
    votos, votos_clonada, es_clonada = votar(ruta)
    print(ruta.name)
    for v in votos:
        print(f"  {v['detector']:<18} puntuación {v['puntuacion']:9.3f}  umbral {v['umbral']:9.3f}  "
              f"vota {'clonada' if v['dice_clonada'] else 'real'}")
    print(f"Resultado: {'VOZ CLONADA' if es_clonada else 'VOZ REAL'} ({votos_clonada} de {len(votos)} votos)")
    print(descripcion(audio))
