"""Reconstrucción 3D con Depth Anything 3 (ByteDance, 2025) sobre un par estéreo.

DA3 predice, para cada vista, profundidad + rayos, de los que se obtienen poses, intrínsecos y la
nube de puntos. El modelo por defecto (DA3NESTED-GIANT-LARGE-1.1) añade una rama de profundidad
métrica, por lo que la salida está en metros sin necesidad de calibración.

Modos (--modo):
  imagenes    solo las dos imágenes. El modelo estima K, poses y escala.
              info.txt informa del fx y del baseline estimados (diagnóstico de la calibración).
  calib_pose  imágenes + K + poses del par rectificado (derecha desplazada +baseline en X).
              DA3 condiciona con ellas y alinea la salida a esas poses, de modo que la escala
              queda fijada por el baseline real. (DA3 solo usa la K si también recibe poses.)

Salidas en --out_dir (a la resolución de trabajo del modelo, ver info.txt):
  depth_meter.npy  profundidad Z de la vista izquierda (m)
  pts3d.npy        (2, H, W, 3) puntos en el sistema de la cámara izquierda (m)
  conf.npy         (2, H, W) confianza
  intrinsics.npy   (2, 3, 3) K a la resolución de trabajo
  camera_poses.npy (2, 4, 4) poses cam2world (OpenCV) respecto a la cámara izquierda
  <par>_vis.png    izquierda | profundidad | confianza
  cloud.ply        nube fusionada de las dos vistas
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

from depth_anything_3.api import DepthAnything3  # noqa: E402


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


def a_4x4(m):
    if m.shape[-2] == 4:
        return m.astype(np.float64)
    out = np.tile(np.eye(4), (len(m), 1, 1))
    out[:, :3, :] = m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left_file", required=True)
    ap.add_argument("--right_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--intrinsic_file", default=None,
                    help="K (9 valores, por filas) en la 1ª línea y baseline (m) en la 2ª, "
                         "referidos a la resolución de las imágenes de entrada")
    ap.add_argument("--modo", default=None, choices=["imagenes", "calib_pose"],
                    help="por defecto: calib_pose si hay --intrinsic_file, si no imagenes")
    ap.add_argument("--modelo", default="DA3NESTED-GIANT-LARGE-1.1",
                    help="checkpoint de depth-anything/ en Hugging Face (p. ej. DA3-LARGE-1.1, "
                         "DA3-BASE, DA3-SMALL; los que no son NESTED no dan escala métrica)")
    ap.add_argument("--process_res", type=int, default=504,
                    help="lado largo de trabajo en px (el modelo se entrenó a 504)")
    ap.add_argument("--z_far", type=float, default=10.0, help="profundidad máxima en la nube (m)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto: GPU si hay CUDA, y si se queda sin memoria se repite en CPU")
    ap.add_argument("--threads", type=int, default=0, help="hilos de CPU (0 = automático)")
    args = ap.parse_args()

    modo = args.modo or ("calib_pose" if args.intrinsic_file else "imagenes")
    if modo == "calib_pose" and not args.intrinsic_file:
        ap.error("--modo calib_pose necesita --intrinsic_file")

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    nombre = os.path.basename(args.left_file).split("_")[0]

    izq = cv2.cvtColor(cv2.imread(args.left_file, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    der = cv2.cvtColor(cv2.imread(args.right_file, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H0, W0 = izq.shape[:2]
    repo = f"depth-anything/{args.modelo}"
    print(f"[DA3 {args.modelo}] {nombre}: {W0}x{H0} modo={modo} en {device}")

    t0 = time.time()
    modelo = DepthAnything3.from_pretrained(repo).eval()
    print(f"  modelo cargado en {time.time() - t0:.1f}s")

    kw = {}
    baseline = None
    if modo == "calib_pose":
        K, baseline = leer_intrinsecos(args.intrinsic_file)
        # w2c (OpenCV). Par rectificado: cámara derecha en +baseline en X => w2c tiene t = -baseline.
        ext = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        ext[1, 0, 3] = -baseline
        kw = dict(extrinsics=ext, intrinsics=np.stack([K, K]), align_to_input_ext_scale=True)

        # La alineación de DA3 (Umeyama sobre los centros de cámara) es degenerada con 2 vistas.
        # Se sustituye por un reescalado directo: baseline estimado -> baseline real.
        def alinear(prediction_ext_in, intr_in, prediction, *_a, **_k):
            c2w_p = np.linalg.inv(a_4x4(prediction.extrinsics))
            b_est = float(np.linalg.norm(c2w_p[1, :3, 3] - c2w_p[0, :3, 3]))
            alinear.b_est, alinear.factor = b_est, baseline / b_est
            prediction.depth = prediction.depth * alinear.factor
            prediction.extrinsics = prediction_ext_in[..., :3, :].numpy()
            prediction.intrinsics = intr_in.numpy()
            return prediction
        modelo._align_to_input_extrinsics_intrinsics = alinear

    def inferir(dev):
        modelo.to(device=dev)
        # en GPU DA3 usa autocast bf16, o fp16 si la GPU no soporta bf16 (p. ej. GTX 16xx)
        with torch.inference_mode():
            return modelo.inference([izq, der], process_res=args.process_res,
                                    process_res_method="upper_bound_resize", **kw)

    t0 = time.time()
    try:
        pred = inferir(device)
    except torch.OutOfMemoryError:
        if args.device == "cuda":
            raise
        print("  sin memoria en la GPU: se repite en CPU (o usa un --modelo más pequeño)")
        modelo.to(device="cpu")
        torch.cuda.empty_cache()
        device = "cpu"
        t0 = time.time()
        pred = inferir(device)
    t_inf = time.time() - t0
    print(f"  inferencia: {t_inf:.1f}s")

    depth_all = pred.depth.astype(np.float64)           # (2, H, W)
    conf = pred.conf.astype(np.float32)
    Ks = pred.intrinsics.astype(np.float64)             # (2, 3, 3) a resolución de trabajo
    w2c = a_4x4(pred.extrinsics)
    imgs = pred.processed_images
    _, H, W = depth_all.shape

    # Retroproyección de cada vista y paso al sistema de la cámara izquierda
    c2w = np.linalg.inv(w2c)
    c2w = np.linalg.inv(c2w[0])[None] @ c2w
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    pts3d = []
    for i in range(2):
        z = depth_all[i]
        x = (u - Ks[i, 0, 2]) * z / Ks[i, 0, 0]
        y = (v - Ks[i, 1, 2]) * z / Ks[i, 1, 1]
        p = np.stack([x, y, z], -1)
        pts3d.append(p @ c2w[i, :3, :3].T + c2w[i, :3, 3])
    pts3d = np.stack(pts3d)
    depth = depth_all[0]

    np.save(os.path.join(args.out_dir, "depth_meter.npy"), depth.astype(np.float32))
    np.save(os.path.join(args.out_dir, "pts3d.npy"), pts3d.astype(np.float32))
    np.save(os.path.join(args.out_dir, "conf.npy"), conf)
    np.save(os.path.join(args.out_dir, "intrinsics.npy"), Ks.astype(np.float32))
    np.save(os.path.join(args.out_dir, "camera_poses.npy"), c2w.astype(np.float32))

    # Visualización: izquierda | profundidad | confianza
    lo, hi = np.percentile(depth, [1, 99])
    d_vis = cv2.applyColorMap((np.clip((depth - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8),
                              cv2.COLORMAP_TURBO)
    c_vis = cv2.applyColorMap(cv2.normalize(conf[0], None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
                              cv2.COLORMAP_VIRIDIS)
    vis = np.hstack([cv2.cvtColor(imgs[0], cv2.COLOR_RGB2BGR), d_vis, c_vis])
    cv2.imwrite(os.path.join(args.out_dir, f"{nombre}_vis.png"), vis)

    # Nube fusionada de las dos vistas
    keep = (pts3d[..., 2] > 0) & (pts3d[..., 2] <= args.z_far) & np.isfinite(pts3d).all(-1)
    guardar_ply(os.path.join(args.out_dir, "cloud.ply"), pts3d[keep], imgs[keep])
    print(f"  nube: {keep.sum()} puntos")

    # Diagnóstico de calibración: K estimada llevada a la resolución original
    # (upper_bound_resize solo redimensiona, sin recorte)
    sx, sy = W / W0, H / H0
    Kp = Ks[0]
    t_rel = c2w[1][:3, 3]
    msg = (f"modelo={repo} modo={modo} device={device}\n"
           f"tiempo_inferencia_s={t_inf:.2f}\n"
           f"entrada={W0}x{H0} trabajo={W}x{H} escala=({sx:.4f}, {sy:.4f})\n"
           f"metrico={bool(pred.is_metric)}\n"
           f"intrinsecos_entrada={os.path.abspath(args.intrinsic_file) if args.intrinsic_file else '-'}\n"
           f"K_estimada_res_original: fx={Kp[0, 0] / sx:.1f} fy={Kp[1, 1] / sy:.1f} "
           f"cx={Kp[0, 2] / sx:.1f} cy={Kp[1, 2] / sy:.1f}\n"
           f"baseline_estimado_m={np.linalg.norm(t_rel):.4f} "
           f"traslacion_derecha_m=({t_rel[0]:.4f}, {t_rel[1]:.4f}, {t_rel[2]:.4f})\n"
           + (f"baseline_estimado_por_modelo_m={alinear.b_est:.4f} "
              f"factor_reescalado_baseline={alinear.factor:.4f}\n" if modo == "calib_pose" else "")
           + f"profundidad_mediana_m={np.median(depth):.4f}\n")
    with open(os.path.join(args.out_dir, "info.txt"), "w") as f:
        f.write(msg)
    print(msg, end="")


if __name__ == "__main__":
    main()
