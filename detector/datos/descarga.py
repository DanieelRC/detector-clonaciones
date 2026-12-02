import tarfile
import urllib.request

from configuracion import CARPETA_AUDIOS, CARPETA_DESCARGAS, URL_HISPASPOOF
from detector.consola import imprimir_una_vez


def descargar(url, destino):
    imprimir_una_vez("Revisando descargas")
    if destino.exists():
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + ".part")
    ya_descargado = parcial.stat().st_size if parcial.exists() else 0
    peticion = urllib.request.Request(url, headers={"Range": f"bytes={ya_descargado}-"})
    print(f"Descargando {destino.name} ...")
    with urllib.request.urlopen(peticion) as respuesta, open(parcial, "ab") as archivo:
        while bloque := respuesta.read(1 << 20):
            archivo.write(bloque)
    parcial.rename(destino)


def extraer_del_tar(particion, nombres):
    print(f"Buscando audios faltantes de {particion}")
    carpeta = CARPETA_AUDIOS / particion
    carpeta.mkdir(parents=True, exist_ok=True)
    faltan = {n for n in nombres if not (carpeta / n).exists()}
    if not faltan:
        return
    archivo_tar = CARPETA_DESCARGAS / f"{particion}.tar"
    descargar(f"{URL_HISPASPOOF}/{particion}.tar", archivo_tar)
    print(f"Extrayendo {len(faltan)} audios de {archivo_tar.name} ...")
    with tarfile.open(archivo_tar) as tar:
        for miembro in tar:
            nombre = miembro.name.split("/")[-1]
            if nombre in faltan:
                (carpeta / nombre).write_bytes(tar.extractfile(miembro).read())
    if particion != "val":
        archivo_tar.unlink()
