from configuracion import CARPETA_AUDIOS, GENERADORES_NUEVOS, PARTICIONES
from detector.datos.descarga import extraer_del_tar
from detector.datos.manifiesto import escribir_manifiesto, revisar_audio, ruta_del_manifiesto, unir_manifiestos
from detector.datos.subconjunto import elegir_subconjunto, leer_metadatos


def preparar(particion, hablantes_de_entrenamiento):
    print(f"Preparando partición {particion}")
    filas = elegir_subconjunto(leer_metadatos(particion), particion)
    extraer_del_tar(particion, [f["archivo"] for f in filas])
    for f in filas:
        f["hablante_nuevo"] = int(f["hablante"] not in hablantes_de_entrenamiento)
        f["generador_nuevo"] = int(f["generador"] in GENERADORES_NUEVOS)
        f["frecuencia_original"], f["duracion"], f["exclusion"] = revisar_audio(CARPETA_AUDIOS / particion / f["archivo"])
    escribir_manifiesto(filas, particion)
    excluidos = sum(1 for f in filas if f["exclusion"])
    print(f"{particion}: {len(filas)} audios ({sum(f['etiqueta'] == 0 for f in filas)} reales), {excluidos} excluidos")


def preparar_todo(particiones):
    hablantes_de_entrenamiento = {f["hablante"] for f in leer_metadatos("train")}
    for particion in particiones:
        preparar(particion, hablantes_de_entrenamiento)
    if all(ruta_del_manifiesto(p).exists() for p in PARTICIONES):
        unir_manifiestos()
