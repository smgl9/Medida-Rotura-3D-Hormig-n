# Visor web de nubes de puntos

Visor 3D en el navegador (three.js r160, incluido en `lib/`, funciona sin internet) para comparar las
nubes de FoundationStereo, DEFOM-Stereo, S2M2, VGGT, MapAnything y Depth Anything 3 sobre los pares de `ImagenesPruebas/`.

## Uso

```bash
cd src/VisorWeb
./ejecutar.sh            # prepara data/ si no existe y abre http://localhost:8000
```

Para regenerar las nubes (p. ej. con la calibración real de la cámara):

```bash
../S2M2/.venv/bin/python preparar_nubes.py --intrinsic_file ruta/K.txt [--max_puntos 200000] [--ajustar_baseline]
```

MapAnything y DA3 aparecen solo en los pares que tengan `ResultadosMapAnything/` o `ResultadosDA3/`
(generados con `src/MapAnything/ejecutar.sh` y `src/DepthAnything3/ejecutar.sh`).

Requiere `numpy` y `opencv-python`. `data/` no se versiona (≈40 MB, se regenera).

## Funciones

- **Par / modelo** en cada panel; **Comparar** muestra dos paneles con las cámaras sincronizadas.
- **Color** RGB o por profundidad; tamaño de punto ajustable.
- **Medir**: clic en dos puntos → distancia 3D y diferencia de profundidad (mm si la nube está en metros).
- **Vista cámara** (tecla R): vuelve al punto de vista de la cámara izquierda.
- Arrastra cualquier `.ply` a un panel (p. ej. `cloud_denoise.ply`) para verlo.

## Notas

- Los tres modelos estéreo se triangulan con los mismos intrínsecos (por defecto
  `FoundationStereo-master/assets/K.txt`, que **no** es la calibración real: la forma es correcta, la escala en mm no).
- VGGT predice los puntos directamente y su escala es arbitraria: sus medidas no están en mm.
- MapAnything y DA3 también predicen los puntos (vista izquierda, a ~250×500 px), pero en metros con su
  **propia** escala estimada, que no coincide entre ellos ni con la de los intrínsecos. Con `--ajustar_baseline`
  se reescalan para que su baseline estimado sea el de `--intrinsic_file`, y así quedan en la misma escala que
  los modelos estéreo (útil para comparar formas). Si se ejecutaron en modo `calib_pose` ya vienen a esa escala.
- `S2M2-XL (conf ≥ 0.5)` elimina los píxeles en los que el propio modelo no confía (fondo lejano, oclusiones).
