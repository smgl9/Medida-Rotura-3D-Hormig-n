"""Reconstrucción 3D métrica con MapAnything (Meta, 2025) sobre un par estéreo.

A diferencia de S2M2 (que solo estima disparidad y triangula con un K externo), MapAnything
regresa directamente la nube de puntos en metros, las poses y los intrínsecos de cada vista.

Modos (--modo):
  imagenes    solo las dos imágenes. El modelo estima K, poses y escala métrica.
              Útil para comprobar la calibración: info.txt informa del baseline y del fx estimados.
  calib       imágenes + K (de --intrinsic_file).
  calib_pose  imágenes + K + poses del par rectificado (cámara derecha desplazada +baseline en X).
              Es el modo más restringido y el que debería dar la escala más fiable
              si K y baseline son correctos.

Salidas en --out_dir (a la resolución de trabajo del modelo, ver info.txt):
  depth_meter.npy  profundidad Z de la vista izquierda (m)
  pts3d.npy        (2, H, W, 3) puntos en el sistema de la cámara izquierda (m)
  conf.npy         (2, H, W) confianza
  mask.npy         (2, H, W) máscara de validez
  intrinsics.npy   (2, 3, 3) K estimadas a la resolución de trabajo
  camera_poses.npy (2, 4, 4) poses cam2world (OpenCV)
  <par>_vis.png    izquierda | profundidad | confianza
  cloud.ply        nube fusionada de las dos vistas (píxeles válidos)
  info.txt
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(HERE, "weights"))

from mapanything.models import MapAnything  # noqa: E402
from mapanything.utils.image import preprocess_inputs  # noqa: E402


def leer_intrinsecos(ruta):
    with open(ruta) as f:
        lineas = f.readlines()
    K = np.array(list(map(float, lineas[0].split())), dtype=np.float32).reshape(3, 3)
    return K, float(lineas[1])


def guardar_ply(ruta, xyz, rgb):
    n = len(xyz)
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    datos = np.empty(n, dt)
    datos["x"], datos["y"], datos["z"] = xyz.T
    datos["r"], datos["g"], datos["b"] = rgb.T
    cab = ("ply\nformat binary_little_endian 1.0\n"
           f"element vertex {n}\n"
           "property double x\nproperty double y\nproperty double z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\n"
           "end_header\n")
    with open(ruta, "wb") as f:
        f.write(cab.encode())
        f.write(datos.tobytes())


def transformacion_preproceso(img):
    """Escala y desplazamiento que aplica preprocess_inputs a los intrínsecos (redimensión + recorte).

    Devuelve (s, ox, oy) tal que fx' = s*fx, cx' = s*cx + ox, cy' = s*cy + oy.
    """
    H, W = img.shape[:2]
    K0 = np.array([[1000.0, 0, W / 2], [0, 1000.0, H / 2], [0, 0, 1]], dtype=np.float32)
    v = preprocess_inputs([{"img": img, "intrinsics": torch.from_numpy(K0)}])[0]
    K1 = v["intrinsics"].reshape(3, 3).cpu().numpy()
    s = K1[0, 0] / 1000.0
    return s, K1[0, 2] - s * W / 2, K1[1, 2] - s * H / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left_file", required=True)
    ap.add_argument("--right_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--intrinsic_file", default=None,
                    help="K (9 valores, por filas) en la 1ª línea y baseline (m) en la 2ª, "
                         "referidos a la resolución de las imágenes de entrada")
    ap.add_argument("--modo", default=None, choices=["imagenes", "calib", "calib_pose"],
                    help="por defecto: calib_pose si hay --intrinsic_file, si no imagenes")
    ap.add_argument("--apache", action="store_true",
                    help="usa los pesos con licencia Apache 2.0 (facebook/map-anything-apache) "
                         "en lugar de los CC BY-NC (facebook/map-anything)")
    ap.add_argument("--no_forzar_baseline", action="store_true",
                    help="en calib_pose, no reescalar la salida para que el baseline coincida con el dado")
    ap.add_argument("--z_far", type=float, default=10.0, help="profundidad máxima en la nube (m)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto: GPU si hay CUDA, y si se queda sin memoria se repite en CPU")
    ap.add_argument("--threads", type=int, default=0, help="hilos de CPU (0 = automático)")
    args = ap.parse_args()

    modo = args.modo or ("calib_pose" if args.intrinsic_file else "imagenes")
    if modo != "imagenes" and not args.intrinsic_file:
        ap.error(f"--modo {modo} necesita --intrinsic_file")

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    nombre = os.path.basename(args.left_file).split("_")[0]

    izq = cv2.cvtColor(cv2.imread(args.left_file, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    der = cv2.cvtColor(cv2.imread(args.right_file, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H0, W0 = izq.shape[:2]
    repo = "facebook/map-anything-apache" if args.apache else "facebook/map-anything"
    print(f"[MapAnything] {nombre}: {W0}x{H0} modo={modo} en {device}")

    t0 = time.time()
    modelo = MapAnything.from_pretrained(repo).eval()
    print(f"  modelo cargado en {time.time() - t0:.1f}s")

    vistas = [{"img": izq}, {"img": der}]
    if modo != "imagenes":
        K, baseline = leer_intrinsecos(args.intrinsic_file)
        for v in vistas:
            v["intrinsics"] = torch.from_numpy(K)
    if modo == "calib_pose":
        # Par rectificado: misma orientación, la derecha desplazada +baseline en X (OpenCV, cam2world)
        T_der = np.eye(4, dtype=np.float32)
        T_der[0, 3] = baseline
        vistas[0]["camera_poses"] = torch.eye(4)
        vistas[1]["camera_poses"] = torch.from_numpy(T_der)
        for v in vistas:
            v["is_metric_scale"] = torch.tensor([True])
    vistas = preprocess_inputs(vistas)

    def inferir(dev):
        modelo.to(dev)
        # amp: bf16 si la GPU lo soporta; si no (p. ej. GTX 16xx), MapAnything usa fp16
        with torch.inference_mode():
            return modelo.infer(vistas, memory_efficient_inference=False,
                                use_amp=(dev == "cuda"), amp_dtype="bf16",
                                apply_mask=True, mask_edges=True)

    t0 = time.time()
    try:
        pred = inferir(device)
    except torch.OutOfMemoryError:
        if args.device == "cuda":
            raise
        print("  sin memoria en la GPU (los pesos fp32 ocupan ~4,6 GB): se repite en CPU")
        modelo.to("cpu")
        torch.cuda.empty_cache()
        device = "cpu"
        t0 = time.time()
        pred = inferir(device)
    t_inf = time.time() - t0
    print(f"  inferencia: {t_inf:.1f}s")

    a = lambda t: t[0].float().cpu().numpy()  # noqa: E731  (quita la dimensión de lote)
    pts3d = np.stack([a(p["pts3d"]) for p in pred])
    conf = np.stack([a(p["conf"]) for p in pred])
    mask = np.stack([a(p["mask"])[..., 0] > 0.5 for p in pred])
    Ks = np.stack([a(p["intrinsics"]) for p in pred])
    poses = np.stack([a(p["camera_poses"]) for p in pred])
    imgs = np.stack([(np.clip(a(p["img_no_norm"]), 0, 1) * 255).astype(np.uint8) for p in pred])
    depth = a(pred[0]["depth_z"])[..., 0]
    H, W = depth.shape

    # Expresar todo en el sistema de la cámara izquierda (para comparar con S2M2)
    w2c0 = np.linalg.inv(poses[0])
    pts3d = pts3d @ w2c0[:3, :3].T + w2c0[:3, 3]
    poses = w2c0[None] @ poses

    # El modelo toma las poses de entrada como guía, no como restricción exacta: el baseline de
    # salida puede diferir del dado. En calib_pose se reescala para que coincida con el real.
    t_rel = poses[1][:3, 3].copy()
    baseline_est = float(np.linalg.norm(t_rel))
    factor = 1.0
    if modo == "calib_pose" and not args.no_forzar_baseline:
        factor = baseline / baseline_est
        pts3d = pts3d * factor
        depth = depth * factor
        poses[:, :3, 3] *= factor

    np.save(os.path.join(args.out_dir, "depth_meter.npy"), depth.astype(np.float32))
    np.save(os.path.join(args.out_dir, "pts3d.npy"), pts3d.astype(np.float32))
    np.save(os.path.join(args.out_dir, "conf.npy"), conf.astype(np.float32))
    np.save(os.path.join(args.out_dir, "mask.npy"), mask)
    np.save(os.path.join(args.out_dir, "intrinsics.npy"), Ks)
    np.save(os.path.join(args.out_dir, "camera_poses.npy"), poses)

    # Visualización: izquierda | profundidad | confianza
    dv = depth.copy()
    dv[~mask[0]] = np.nan
    lo, hi = np.nanpercentile(dv, [1, 99])
    d_vis = cv2.applyColorMap((np.clip((np.nan_to_num(dv, nan=hi) - lo) / (hi - lo + 1e-9), 0, 1)
                               * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    d_vis[~mask[0]] = 0
    c = np.log(conf[0])
    c_vis = cv2.applyColorMap(cv2.normalize(c, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
                              cv2.COLORMAP_VIRIDIS)
    vis = np.hstack([cv2.cvtColor(imgs[0], cv2.COLOR_RGB2BGR), d_vis, c_vis])
    cv2.imwrite(os.path.join(args.out_dir, f"{nombre}_vis.png"), vis)

    # Nube fusionada de las dos vistas
    keep = mask & (pts3d[..., 2] > 0) & (pts3d[..., 2] <= args.z_far)
    guardar_ply(os.path.join(args.out_dir, "cloud.ply"), pts3d[keep], imgs[keep])
    print(f"  nube: {keep.sum()} puntos")

    # Diagnóstico de calibración: K estimada llevada a la resolución original
    s, ox, oy = transformacion_preproceso(izq)
    Kp = Ks[0]
    fx_o, fy_o = Kp[0, 0] / s, Kp[1, 1] / s
    cx_o, cy_o = (Kp[0, 2] - ox) / s, (Kp[1, 2] - oy) / s
    msg = (f"modelo={repo} modo={modo} device={device}\n"
           f"tiempo_inferencia_s={t_inf:.2f}\n"
           f"entrada={W0}x{H0} trabajo={W}x{H} escala={s:.4f}\n"
           f"intrinsecos_entrada={os.path.abspath(args.intrinsic_file) if args.intrinsic_file else '-'}\n"
           f"K_estimada_res_original: fx={fx_o:.1f} fy={fy_o:.1f} cx={cx_o:.1f} cy={cy_o:.1f}\n"
           f"baseline_estimado_m={baseline_est:.4f} "
           f"traslacion_derecha_m=({t_rel[0]:.4f}, {t_rel[1]:.4f}, {t_rel[2]:.4f})\n"
           f"factor_reescalado_baseline={factor:.4f}\n"
           f"profundidad_mediana_m={np.median(depth[mask[0]]):.4f}\n"
           f"escala_metrica_aplicada={a(pred[0]['metric_scaling_factor']).item():.4f}\n"
           f"validos={mask.mean():.4f}\n")
    with open(os.path.join(args.out_dir, "info.txt"), "w") as f:
        f.write(msg)
    print(msg, end="")


if __name__ == "__main__":
    main()
