# MapAnything (Meta, 2025)

Integración de [MapAnything](https://github.com/facebookresearch/map-anything) para comparar con S2M2,
FoundationStereo y VGGT. Código original en `map-anything/` (código Apache 2.0; se ha eliminado `assets/`).

A diferencia de S2M2, **es un modelo de reconstrucción 3D**: regresa directamente la nube de puntos métrica,
las poses y los intrínsecos de cada vista. Además admite como entrada opcional la calibración (K) y las poses,
lo que permite fijar la escala real con el baseline del par estéreo.

## Instalación (CPU, sin conda)

```bash
cd src/MapAnything
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.venv uv pip install -e ./map-anything
```

Los pesos se descargan de Hugging Face la primera vez y se guardan en `weights/` (≈ 4,5 GB):
- `facebook/map-anything` (por defecto): licencia **CC BY-NC 4.0**, solo uso no comercial.
- `facebook/map-anything-apache` (`--apache`): licencia Apache 2.0.

### GPU (CUDA)

Con GPU NVIDIA, reinstalar torch con CUDA (con el driver 595 vale `cu132`; la GTX 1650, sm_75, está soportada):

```bash
VIRTUAL_ENV=.venv uv pip install --reinstall-package torch --reinstall-package torchvision torch==2.15.0 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
```

Los pesos fp32 ocupan ~4,6 GB, así que no caben en una GPU de 4 GB (GTX 1650): con `--device auto` se intenta en GPU y, si se queda sin memoria, se repite en CPU. Sin bf16 (GTX 16xx) usa fp16.
El script elige solo el dispositivo (`--device auto|cuda|cpu`).

## Uso

```bash
./ejecutar.sh izquierda.png derecha.png dir_resultados [intrinsecos.txt] [imagenes|calib|calib_pose]
```

`intrinsecos.txt` tiene el mismo formato que el de FoundationStereo/S2M2: K (9 valores por filas) en la
primera línea y baseline en metros en la segunda, **referidos a la resolución de las imágenes de entrada**.

| Modo | Entradas al modelo | Para qué |
|---|---|---|
| `imagenes` (por defecto sin K) | solo imágenes | El modelo estima K, poses y escala. `info.txt` da el fx y el baseline estimados: sirve para validar la calibración. |
| `calib` | imágenes + K | Escala estimada por el modelo, geometría de cámara fija. |
| `calib_pose` (por defecto con K) | imágenes + K + poses rectificadas (+baseline en X) | Escala impuesta por el baseline real. El más fiable si la calibración es correcta. |

En `calib_pose` el modelo usa las poses como guía, no como restricción exacta (p. ej. se le da 27 mm y
devuelve 40 mm). Por eso, por defecto, la salida se reescala para que el baseline coincida con el dado;
`info.txt` registra el baseline estimado y el factor aplicado. Se desactiva con `--no_forzar_baseline`.

Salidas (a la resolución de trabajo del modelo, ~518 px en el lado largo; ver `info.txt`):
`depth_meter.npy` (vista izquierda), `pts3d.npy` (2×H×W×3, en el sistema de la cámara izquierda),
`conf.npy`, `mask.npy`, `intrinsics.npy`, `camera_poses.npy`, `<par>_vis.png`
(izquierda | profundidad | confianza), `cloud.ply` (las dos vistas fusionadas) e `info.txt`.
