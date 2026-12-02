# S2M2 (ICCV 2025)

Integración de [S²M²](https://github.com/junhong-3dv/s2m2) (3.º en Middlebury v3, mejor modelo con código público)
para comparar con FoundationStereo y DEFOM-Stereo. Código original en `s2m2/` (licencia CC BY-NC 4.0, solo uso no comercial;
se han eliminado sus imágenes de ejemplo `data/` y `fig/`).

## Instalación (CPU, sin conda)

```bash
cd src/S2M2
uv venv .venv --python 3.10
VIRTUAL_ENV=.venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=.venv uv pip install opencv-python-headless numpy   # opcional: open3d (genera cloud_denoise.ply)
mkdir weights
curl -L -o weights/CH384NTR3.pth https://huggingface.co/minimok/s2m2/resolve/main/CH384NTR3.pth   # XL
curl -L -o weights/CH256NTR3.pth https://huggingface.co/minimok/s2m2/resolve/main/CH256NTR3.pth   # L (opcional)
```

### GPU (CUDA)

Con GPU NVIDIA, reinstalar torch con CUDA (con el driver 595 vale `cu132`; la GTX 1650, sm_75, está soportada):

```bash
VIRTUAL_ENV=.venv uv pip install --reinstall-package torch torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
```

S2M2-XL en fp16 tiene un pico de ~2,7 GiB: en una GTX 1650 (4 GB) solo cabe si el escritorio ocupa poca memoria de vídeo (< ~600 MiB; cerrar navegador/VS Code). Tarda ~30 s por par (la GPU va al 100 %), frente a ~40–55 s en CPU.
El script elige solo el dispositivo (`--device auto|cuda|cpu`).

## Uso

```bash
./ejecutar.sh izquierda.png derecha.png dir_resultados [intrinsecos.txt] [S|M|L|XL]
```

Por defecto usa `FoundationStereo-master/assets/K.txt` (los mismos intrínsecos con los que se generaron
los resultados de FoundationStereo) y el modelo XL.

Salidas: `disp.npy` (disparidad, px), `depth_meter.npy`, `conf.npy` (confianza 0–1), `occ.npy` (0 = ocluido),
`<par>_vis.png` (izquierda | disparidad | confianza), `cloud.ply`, `info.txt`.
