# Depth Anything 3 (ByteDance, 2025)

Integración de [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) para comparar con
S2M2, MapAnything y VGGT. Código original en `Depth-Anything-3/` (código Apache 2.0; se ha eliminado `assets/`).

Como MapAnything y VGGT, **es un modelo de reconstrucción 3D**: predice profundidad y rayos por vista,
de los que salen las poses, los intrínsecos y la nube de puntos. El modelo por defecto
(`DA3NESTED-GIANT-LARGE-1.1`) combina el modelo multivista con una rama de profundidad métrica, así que
la salida está en metros.

## Instalación (CPU, sin conda)

`xformers` es opcional y en CPU no hace falta (si se instala con pip arrastra torch con CUDA), por eso
el paquete se instala con `--no-deps` y las dependencias a mano:

```bash
cd src/DepthAnything3
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.venv uv pip install --no-deps -e ./Depth-Anything-3
VIRTUAL_ENV=.venv uv pip install trimesh einops huggingface_hub imageio "numpy<2" opencv-python-headless \
    open3d requests typer pillow omegaconf evo e3nn "moviepy==1.0.3" plyfile pillow_heif safetensors pycolmap addict
```

Los pesos se descargan de Hugging Face la primera vez y se guardan en `weights/`.
Licencias: `DA3NESTED-*`, `DA3-GIANT*` y `DA3-LARGE*` son **CC BY-NC 4.0** (solo uso no comercial);
`DA3-BASE`, `DA3-SMALL`, `DA3METRIC-LARGE` y `DA3MONO-LARGE` son Apache 2.0. Se elige con `--modelo`.

### GPU (CUDA)

Con GPU NVIDIA, reinstalar torch con CUDA (con el driver 595 vale `cu132`; la GTX 1650, sm_75, está soportada):

```bash
VIRTUAL_ENV=.venv uv pip install --reinstall-package torch --reinstall-package torchvision torch==2.15.0 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
```

`DA3NESTED-GIANT-LARGE-1.1` (1.400 M parámetros, ~5,6 GB en fp32) no cabe en una GPU de 4 GB (GTX 1650): con `--device auto` se intenta en GPU y, si se queda sin memoria, se repite en CPU (comprobado). Para usar la GPU hay que elegir un `--modelo` más pequeño (`DA3-LARGE-1.1`, `DA3-BASE`), que no da escala métrica.
El script elige solo el dispositivo (`--device auto|cuda|cpu`).

## Uso

```bash
./ejecutar.sh izquierda.png derecha.png dir_resultados [intrinsecos.txt] [imagenes|calib_pose]
```

`intrinsecos.txt` tiene el mismo formato que el de FoundationStereo/S2M2: K (9 valores por filas) en la
primera línea y baseline en metros en la segunda, referidos a la resolución de las imágenes de entrada.

| Modo | Entradas al modelo | Para qué |
|---|---|---|
| `imagenes` (por defecto sin K) | solo imágenes | El modelo estima K, poses y escala. `info.txt` da el fx y el baseline estimados: sirve para validar la calibración. |
| `calib_pose` (por defecto con K) | imágenes + K + poses rectificadas (+baseline en X) | DA3 condiciona con las poses y alinea la salida a ellas: la escala queda fijada por el baseline real. |

DA3 solo usa la K si también recibe poses, por eso no hay modo `calib` como en MapAnything.

La alineación a las poses de entrada que trae DA3 (Umeyama sobre los centros de cámara) es degenerada con
solo 2 vistas y falla. En `calib_pose` el script la sustituye por un reescalado directo para que el
baseline estimado por el modelo coincida con el dado; `info.txt` registra ambos y el factor aplicado.

Salidas (a la resolución de trabajo, 504 px en el lado largo por defecto, `--process_res`):
`depth_meter.npy` (vista izquierda), `pts3d.npy` (2×H×W×3, en el sistema de la cámara izquierda),
`conf.npy`, `intrinsics.npy`, `camera_poses.npy`, `<par>_vis.png` (izquierda | profundidad | confianza),
`cloud.ply` (las dos vistas fusionadas) e `info.txt`.
