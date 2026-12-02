# Detector de voces sintéticas en español

Decide si un audio en español es **voz real** o **voz sintética** (generada por clonación de voz) y compara cinco detectores que funcionan en CPU, sin tarjeta gráfica.

| Detector | Qué mira del audio | Cómo decide |
|---|---|---|
| LFCC + GMM | 60 coeficientes LFCC de cada ventana de 20 ms con voz | Dos modelos de mezcla gaussiana (GMM): uno de voz real y otro de voz sintética |
| LFCC + MLP | Las mismas ventanas | Perceptrón multicapa (MLP) que califica cada ventana; se promedian |
| LFCC + LPC + MLP | Las mismas ventanas con 16 coeficientes de predicción lineal (LPC) más | Perceptrón multicapa |
| WavLM + RL | Una capa de WavLM, un modelo de voz preentrenado | Regresión logística (RL) |
| WavLM + MLP | La misma capa de WavLM | Perceptrón multicapa |

Además, un **clasificador de control** usa solo la duración, la proporción de silencio y la frecuencia de muestreo original. Sirve para saber si el conjunto de datos tiene "atajos" que delatan la respuesta.

## Resultados

EER (tasa de error igual: el punto donde las voces sintéticas aceptadas y las reales rechazadas son iguales; menor es mejor) en la partición de prueba:

| Detector | Prueba completa | Hablantes y generadores vistos | Hablantes nuevos | Generadores nuevos |
|---|---|---|---|---|
| LFCC + GMM | 11.87 % | 8.60 % | 17.53 % | **2.70 %** |
| LFCC + MLP | 11.36 % | 2.17 % | 14.81 % | 6.97 % |
| LFCC + LPC + MLP | 10.49 % | 1.24 % | 13.16 % | 5.92 % |
| **WavLM + RL** | **4.17 %** | **0.22 %** | **0.58 %** | 3.33 % |
| WavLM + MLP | 7.32 % | 0.24 % | 1.55 % | 6.78 % |
| Control (sin escuchar la voz) | 6.46 % | 12.52 % | 8.04 % | 0.00 % |

- **WavLM + RL** es el mejor detector y el único que supera al control. Generaliza a hablantes nuevos (0.58 %). Su punto débil es Fish-Speech: detecta el 72.5 % de esos audios.
- Los modelos acústicos usan solo **ventanas con voz**. Si también ven el silencio, su EER baja a 4–4.5 %, porque el silencio de las grabaciones reales y sintéticas es distinto. Es un atajo, no detección de voz clonada.
- El control obtiene 0.00 % con generadores nuevos porque Fish-Speech y XTTS-v1 entregan audio a frecuencias de muestreo que ningún audio real tiene.

## Datos

Se usa [HISPASpoof](https://huggingface.co/datasets/purdueviperlab/HISPASpoof) con su partición oficial:

| Partición | Archivo | Audios usados |
|---|---|---|
| Entrenamiento | `train.tar` (6 GB) | Todos los reales y 1 050 sintéticos por generador |
| Validación | `val.tar` (0.7 GB) | Todos |
| Prueba | `test.tar` (9.4 GB) | Todos los reales; 600 por generador conocido y 1 200 por generador nuevo |

La prueba incluye **6 hablantes** y **2 generadores** (Fish-Speech y XTTS-v1) que no aparecen en entrenamiento. Por eso los resultados se reportan en cuatro condiciones: prueba completa, hablantes y generadores vistos, hablantes nuevos y generadores nuevos.

## Requisitos

- **Python 3.12** (también debería funcionar con 3.10 o 3.11). En Windows usa el instalador oficial de [python.org](https://www.python.org/downloads/). El Python de MSYS2/MinGW no puede instalar PyTorch.
- **35 GB libres** durante la descarga. Al terminar la etapa preparar se borran los `.tar` y quedan unos 6 GB de audios.
- No hace falta tarjeta gráfica.

## Instalación

```bash
git clone https://github.com/DanieelRC/detector-clonaciones.git
cd detector-clonaciones
python -m venv .venv
```

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Ejecución

Todo se ejecuta desde `main.py`, una etapa a la vez y en este orden:

```bash
python main.py preparar   # 1. descarga, elige los audios y escribe el manifiesto
python main.py extraer    # 2. convierte cada audio en números (WavLM, LFCC, LPC)
python main.py entrenar   # 3. entrena los cinco detectores y el control
python main.py evaluar    # 4. mide EER, AUC y exactitud y compara los detectores
python main.py graficas   # 5. dibuja las figuras
```

`python main.py todo` corre las cinco etapas seguidas. `preparar` y `extraer` aceptan una sola partición: `python main.py extraer test`.

| Etapa | Qué hace | Tiempo aproximado (CPU de 6 núcleos) |
|---|---|---|
| preparar | Descarga unos 16 GB, extrae los ~17 000 audios elegidos y revisa que se puedan usar | 1–2 h, según la conexión |
| extraer | WavLM (13 capas) y LFCC/LPC por ventana | ~1.5 h |
| entrenar | Elige la capa de WavLM con validación, entrena y guarda los modelos con su umbral | ~25 min |
| evaluar | Métricas por condición, intervalos por hablante, comparaciones y tiempo de respuesta | ~5 min |
| graficas | Figuras en PDF y PNG | < 1 min |

Todo lo que se genera queda en `salidas/` (no se sube a GitHub).

### Interfaz con votación de los cinco detectores

```bash
python main.py interfaz
```

Abre una ventana mínima.

- El botón **Elegir audio de prueba al azar** toma un audio de la partición de prueba y lo analiza con los cinco detectores.
- Cada detector vota "clonada" si su puntuación alcanza el umbral que eligió en validación. Si 3 o más de los 5 votan "clonada", el resultado es **voz clonada**.
- La ventana muestra la puntuación, el umbral y el voto de cada detector, la respuesta correcta y si la votación acertó.
- **Escuchar** abre el audio con el reproductor del sistema.

Sin ventana: `python main.py interfaz --consola` imprime el mismo análisis.

### Analizar un audio propio

Para analizar un audio con el mejor detector (WavLM + regresión logística):

```bash
python main.py detectar ruta/al/audio.wav
```

```
Probabilidad de voz sintética: 99.8%
Resultado: SINTÉTICA
```

## Organización del código

Cada carpeta de `detector/` es una etapa del sistema y responde una pregunta:

```
main.py                      punto de entrada: python main.py <etapa>
configuracion.py             todos los parámetros: rutas, semillas, tamaños, épocas
detector/
├── datos/                   ¿De dónde salen los audios?
│   ├── descarga.py          descargar HISPASpoof y extraer los audios del .tar
│   ├── subconjunto.py       leer metadatos y elegir el subconjunto balanceado
│   ├── manifiesto.py        revisar cada audio y escribir/leer el manifiesto
│   └── preparar.py          etapa 1
├── caracteristicas/         ¿Cómo se convierte un audio en números?
│   ├── senal.py             cargar, normalizar, cortar en ventanas, voz y silencio
│   ├── lfcc.py              coeficientes cepstrales en escala lineal
│   ├── lpc.py               predicción lineal con Levinson-Durbin
│   ├── wavlm.py             media y desviación de las 13 capas de WavLM
│   └── extraer.py           etapa 2
├── modelos/                 ¿Cómo decide cada detector?
│   ├── cuadros.py           muestrear ventanas por clase
│   ├── gmm.py               modelos de mezcla gaussiana
│   ├── regresion.py         regresión logística
│   ├── perceptron.py        perceptrón multicapa
│   └── entrenar.py          etapa 3
├── evaluacion/              ¿Cómo se sabe si funciona?
│   ├── metricas.py          FAR, FRR, EER e intervalos por hablante
│   ├── evaluar.py           etapa 4
│   └── graficas.py          etapa 5
├── aplicacion/              ¿Cómo se usa?
│   ├── detectar.py          analizar un audio propio
│   └── interfaz.py          ventana con votación de los cinco detectores
└── consola.py               imprimir_una_vez: avisa qué hace una función que se llama miles de veces
salidas/                     audios, características, modelos, figuras y resultados (se generan)
```

## Cómo se evalúa

- El umbral de cada detector se fija en **validación**: el punto donde las voces sintéticas aceptadas (FAR) y las reales rechazadas (FRR) son iguales. Ese valor es la **tasa de error igual (EER)**.
- En prueba se reportan EER, área bajo la curva ROC (AUC) y exactitud.
- Los intervalos del 95 % se obtienen remuestreando **hablantes** de prueba.
- Los perceptrones se entrenan con cinco semillas y se reporta la media.

## Créditos de los datos

HISPASpoof: M. Risques, K. Bhagtani, A. K. S. Yadav y E. J. Delp, «HISPASpoof: A New Dataset For Spanish Speech Forensics», arXiv:2509.09155, 2025. Consulta las condiciones de uso en su página de Hugging Face.
