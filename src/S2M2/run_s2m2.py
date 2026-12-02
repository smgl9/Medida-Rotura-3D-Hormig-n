"""Inferencia S2M2 (ICCV 2025) sobre un par estéreo rectificado.

Genera en --out_dir los mismos productos que FoundationStereo para poder comparar:
  disp.npy, depth_meter.npy, occ.npy, conf.npy, <nombre>_vis.png, cloud.ply
  (y cloud_denoise.ply si open3d está instalado).

Funciona en CPU (no usa eventos CUDA como el demo original).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "s2m2", "src"))
from s2m2.core.model.s2m2 import S2M2  # noqa: E402
from s2m2.core.utils.image_utils import image_pad, image_crop  # noqa: E402

MODELOS = {
    "S": (128, 1),
    "M": (192, 2),
    "L": (256, 3),
    "XL": (384, 3),
}


def cargar_modelo(tipo, pesos_dir, refine_iter, device):
    ch, ntr = MODELOS[tipo]
    modelo = S2M2(feature_channels=ch, dim_expansion=1, num_transformer=ntr,
                  use_positivity=True, refine_iter=refine_iter)
    ckpt = torch.load(os.path.join(pesos_dir, f"CH{ch}NTR{ntr}.pth"),
                      map_location="cpu", weights_only=True)
    modelo.my_load_state_dict(ckpt["state_dict"])
    return modelo.eval().to(device)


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left_file", required=True)
    ap.add_argument("--right_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--intrinsic_file",
                    default=os.path.join(HERE, "..", "FoundationStereo",
                                         "FoundationStereo-master", "assets", "K.txt"),
                    help="K (9 valores, por filas) en la 1ª línea y baseline (m) en la 2ª")
    ap.add_argument("--model_type", default="XL", choices=list(MODELOS))
    ap.add_argument("--weights_dir", default=os.path.join(HERE, "weights"))
    ap.add_argument("--num_refine", type=int, default=3)
    ap.add_argument("--z_far", type=float, default=10.0, help="profundidad máxima en la nube (m)")
    ap.add_argument("--min_conf", type=float, default=0.0,
                    help="descarta de la nube los píxeles con confianza menor que este valor")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto: GPU si hay CUDA, y si se queda sin memoria se repite en CPU")
    ap.add_argument("--threads", type=int, default=0, help="hilos de CPU (0 = automático)")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)
    nombre = os.path.basename(args.left_file).split("_")[0]

    izq = cv2.cvtColor(cv2.imread(args.left_file, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    der = cv2.cvtColor(cv2.imread(args.right_file, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = izq.shape[:2]
    print(f"[S2M2-{args.model_type}] {nombre}: {W}x{H} en {device}")

    t0 = time.time()
    modelo = cargar_modelo(args.model_type, args.weights_dir, args.num_refine, torch.device("cpu"))
    print(f"  modelo cargado en {time.time() - t0:.1f}s")

    a0 = image_pad(torch.from_numpy(izq).permute(2, 0, 1)[None].float(), 32)
    b0 = image_pad(torch.from_numpy(der).permute(2, 0, 1)[None].float(), 32)

    def inferir(dev):
        modelo.to(dev)
        a, b = a0.to(dev), b0.to(dev)
        with torch.inference_mode():
            if dev.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    return modelo(a, b)
            return modelo(a, b)

    t0 = time.time()
    try:
        disp, occ, conf = inferir(device)
    except torch.OutOfMemoryError:
        if args.device == "cuda":
            raise
        print("  sin memoria en la GPU: se repite en CPU")
        modelo.to("cpu")
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        t0 = time.time()
        disp, occ, conf = inferir(device)
    t_inf = time.time() - t0
    print(f"  inferencia: {t_inf:.1f}s")

    disp = image_crop(disp, (H, W)).squeeze().float().cpu().numpy()
    occ = image_crop(occ, (H, W)).squeeze().float().cpu().numpy()
    conf = image_crop(conf, (H, W)).squeeze().float().cpu().numpy()
    np.save(os.path.join(args.out_dir, "disp.npy"), disp)
    np.save(os.path.join(args.out_dir, "occ.npy"), occ)
    np.save(os.path.join(args.out_dir, "conf.npy"), conf)

    # Visualización: izquierda | disparidad | confianza
    d_vis = cv2.applyColorMap(cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
                              cv2.COLORMAP_TURBO)
    c_vis = cv2.applyColorMap((np.clip(conf, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    vis = np.hstack([cv2.cvtColor(izq, cv2.COLOR_RGB2BGR), d_vis, c_vis])
    cv2.imwrite(os.path.join(args.out_dir, f"{nombre}_vis.png"), vis)

    # Profundidad y nube de puntos (mismo criterio que run_demo.py de FoundationStereo)
    K, baseline = leer_intrinsecos(args.intrinsic_file)
    d = disp.copy()
    xx = np.arange(W)[None, :].repeat(H, 0)
    d[(xx - d) < 0] = np.inf          # remove_invisible
    d[d <= 0] = np.inf
    depth = K[0, 0] * baseline / d
    np.save(os.path.join(args.out_dir, "depth_meter.npy"), depth.astype(np.float32))

    yy = np.arange(H)[:, None].repeat(W, 1)
    z = depth
    x = (xx - K[0, 2]) * z / K[0, 0]
    y = (yy - K[1, 2]) * z / K[1, 1]
    xyz = np.stack([x, y, z], -1).reshape(-1, 3)
    rgb = izq.reshape(-1, 3)
    keep = (xyz[:, 2] > 0) & (xyz[:, 2] <= args.z_far)
    if args.min_conf > 0:
        keep &= conf.reshape(-1) >= args.min_conf
    guardar_ply(os.path.join(args.out_dir, "cloud.ply"), xyz[keep], rgb[keep])
    print(f"  nube: {keep.sum()} puntos")

    try:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(os.path.join(args.out_dir, "cloud.ply"))
        _, ind = pcd.remove_radius_outlier(nb_points=30, radius=0.03)
        o3d.io.write_point_cloud(os.path.join(args.out_dir, "cloud_denoise.ply"),
                                 pcd.select_by_index(ind))
        print(f"  nube filtrada: {len(ind)} puntos")
    except ImportError:
        print("  (open3d no instalado: se omite cloud_denoise.ply)")

    with open(os.path.join(args.out_dir, "info.txt"), "w") as f:
        f.write(f"modelo=S2M2-{args.model_type} refine={args.num_refine} device={device}\n"
                f"tiempo_inferencia_s={t_inf:.2f}\n"
                f"intrinsecos={os.path.abspath(args.intrinsic_file)}\n"
                f"conf_media={conf.mean():.4f} ocluidos={(occ < 0.5).mean():.4f}\n")


if __name__ == "__main__":
    main()
