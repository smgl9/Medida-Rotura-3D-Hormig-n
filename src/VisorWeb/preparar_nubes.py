"""Convierte los resultados de los modelos en nubes ligeras para el visor web.

Lee, para cada par de ImagenesPruebas/:
  - FoundationStereo  ResultadosFoundationStereo/depth_meter.npy
  - DEFOM-Stereo      ResultadosDEFOMStereo/<par>_defomstereo_vitl_sceneflow.npy (disparidad)
  - S2M2              ResultadosS2M2/depth_meter.npy (+ conf.npy -> variante filtrada)
  - VGGT              src/App/Prueba/<par>/predictions.npz (world_points, escala arbitraria)
  - MapAnything       ResultadosMapAnything/pts3d.npy (+ mask.npy, <par>_vis.png, info.txt)
  - Depth Anything 3  ResultadosDA3/pts3d.npy (+ <par>_vis.png, info.txt)
    (puntos predichos por la red en metros, vista izquierda; con --ajustar_baseline se
    reescalan al baseline de --intrinsic_file)

Los tres modelos estéreo se triangulan con los MISMOS intrínsecos (--intrinsic_file) para que
sean comparables. Escribe en data/:
  manifest.json                    lista de nubes
  <par>/<modelo>.bin               float32 xyz (N*3) seguido de uint8 rgb (N*3)

Solo necesita numpy y opencv (p. ej. el entorno de src/S2M2/.venv).
"""
import argparse
import json
import os

import cv2
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
PRUEBAS = os.path.join(RAIZ, "ImagenesPruebas")
K_DEFECTO = os.path.join(RAIZ, "src", "FoundationStereo", "FoundationStereo-master", "assets", "K.txt")


def leer_K(ruta):
    with open(ruta) as f:
        lineas = f.readlines()
    K = np.array(list(map(float, lineas[0].split())), dtype=np.float64).reshape(3, 3)
    return K, float(lineas[1])


def depth_a_xyz(depth, K):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], -1)


def disp_a_depth(disp, K, B):
    d = disp.astype(np.float64).copy()
    u = np.arange(d.shape[1])[None, :]
    d[(u - d) < 0] = np.inf  # remove_invisible, igual que FoundationStereo
    d[d <= 0] = np.inf
    return K[0, 0] * B / d


def submuestrear(xyz, rgb, n_max, rng):
    if len(xyz) > n_max:
        idx = rng.choice(len(xyz), n_max, replace=False)
        idx.sort()
        xyz, rgb = xyz[idx], rgb[idx]
    return xyz, rgb


def guardar(par, modelo, etiqueta, xyz, rgb, unidades, nota, args, rng, manifest):
    xyz, rgb = submuestrear(xyz, rgb, args.max_puntos, rng)
    os.makedirs(os.path.join(args.salida, par), exist_ok=True)
    rel = f"{par}/{modelo}.bin"
    with open(os.path.join(args.salida, rel), "wb") as f:
        f.write(xyz.astype("<f4").tobytes())
        f.write(rgb.astype(np.uint8).tobytes())
    manifest.append({"par": par, "modelo": modelo, "etiqueta": etiqueta, "archivo": rel,
                     "puntos": int(len(xyz)), "unidades": unidades, "nota": nota})
    print(f"  {rel}: {len(xyz)} puntos")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--intrinsic_file", default=K_DEFECTO)
    ap.add_argument("--max_puntos", type=int, default=200_000)
    ap.add_argument("--z_far", type=float, default=10.0, help="descarta puntos estéreo más lejanos (m)")
    ap.add_argument("--conf_s2m2", type=float, default=0.5, help="umbral de la variante S2M2 filtrada")
    ap.add_argument("--conf_vggt", type=float, default=3.0, help="umbral de world_points_conf de VGGT")
    ap.add_argument("--ajustar_baseline", action="store_true",
                    help="reescala MapAnything y DA3 para que su baseline estimado coincida con el de "
                         "--intrinsic_file (misma escala que los modelos estéreo)")
    ap.add_argument("--salida", default=os.path.join(AQUI, "data"))
    args = ap.parse_args()

    K, B = leer_K(args.intrinsic_file)
    rng = np.random.default_rng(0)
    manifest = []
    nota_k = f"Intrínsecos: {os.path.relpath(args.intrinsic_file, RAIZ)} (fx={K[0, 0]:.1f}, B={B} m)"

    for par in sorted(os.listdir(PRUEBAS)):
        base = os.path.join(PRUEBAS, par)
        izq = os.path.join(base, f"{par}_left.png")
        if not os.path.isfile(izq):
            continue
        print(f"[{par}]")
        rgb_img = cv2.cvtColor(cv2.imread(izq), cv2.COLOR_BGR2RGB)
        rgb_flat = rgb_img.reshape(-1, 3)

        def estereo(modelo, etiqueta, depth, extra_mask=None, nota=nota_k):
            xyz = depth_a_xyz(depth, K).reshape(-1, 3)
            m = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0) & (xyz[:, 2] <= args.z_far)
            if extra_mask is not None:
                m &= extra_mask.reshape(-1)
            guardar(par, modelo, etiqueta, xyz[m], rgb_flat[m], "m", nota, args, rng, manifest)

        f = os.path.join(base, "ResultadosFoundationStereo", "depth_meter.npy")
        if os.path.isfile(f):
            # depth_meter de FoundationStereo ya usa K.txt; se re-escala si se pide otra K
            d = np.load(f).astype(np.float64)
            disp = np.where(d > 0, 754.6680908203125 * 0.063 / np.where(d > 0, d, 1), 0)
            estereo("foundationstereo", "FoundationStereo", disp_a_depth(disp, K, B))

        f = os.path.join(base, "ResultadosDEFOMStereo", f"{par}_defomstereo_vitl_sceneflow.npy")
        if os.path.isfile(f):
            disp = np.abs(np.load(f).squeeze())
            estereo("defom", "DEFOM-Stereo", disp_a_depth(disp, K, B))

        f = os.path.join(base, "ResultadosS2M2", "disp.npy")
        if os.path.isfile(f):
            disp = np.load(f)
            depth = disp_a_depth(disp, K, B)
            estereo("s2m2", "S2M2-XL", depth)
            fc = os.path.join(base, "ResultadosS2M2", "conf.npy")
            if os.path.isfile(fc):
                conf = np.load(fc)
                estereo("s2m2_conf", f"S2M2-XL (conf ≥ {args.conf_s2m2})", depth, conf >= args.conf_s2m2,
                        nota_k + f"; solo píxeles con confianza ≥ {args.conf_s2m2}")

        f = os.path.join(RAIZ, "src", "App", "Prueba", par, "predictions.npz")
        if os.path.isfile(f):
            z = np.load(f)
            xyz = z["world_points"][0, 0].reshape(-1, 3)
            img = np.transpose(z["images"][0, 0], (1, 2, 0))
            if img.max() <= 1.5 and img.min() >= -0.01:   # [0,1]
                rgb = img
            else:                                           # normalizada ImageNet
                rgb = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8).reshape(-1, 3)
            m = np.isfinite(xyz).all(1)
            if "world_points_conf" in z.files:
                m &= z["world_points_conf"][0, 0].reshape(-1) >= args.conf_vggt
            guardar(par, "vggt", "VGGT", xyz[m], rgb[m], "arbitrarias",
                    f"Puntos predichos directamente por la red (518×518), escala arbitraria; "
                    f"conf ≥ {args.conf_vggt}", args, rng, manifest)

        # Modelos de reconstrucción 3D métrica (vista izquierda, sistema de la cámara izquierda, m)
        for carpeta, modelo, etiqueta in (("ResultadosMapAnything", "mapanything", "MapAnything"),
                                          ("ResultadosDA3", "da3", "Depth Anything 3")):
            d = os.path.join(base, carpeta)
            if not os.path.isfile(os.path.join(d, "pts3d.npy")):
                continue
            pts = np.load(os.path.join(d, "pts3d.npy"))[0].astype(np.float64)   # (H, W, 3)
            H, W = pts.shape[:2]
            vis = cv2.imread(os.path.join(d, f"{par}_vis.png"))
            rgb = cv2.cvtColor(vis[:, :W], cv2.COLOR_BGR2RGB).reshape(-1, 3)  # imagen procesada
            info = {}
            with open(os.path.join(d, "info.txt")) as fh:
                for linea in fh:
                    for campo in linea.split():
                        if "=" in campo:
                            k, v = campo.split("=", 1)
                            info[k] = v
            m = np.isfinite(pts).all(-1) & (pts[..., 2] > 0) & (pts[..., 2] <= args.z_far)
            if os.path.isfile(os.path.join(d, "mask.npy")):
                m &= np.load(os.path.join(d, "mask.npy"))[0]
            b_est = float(info.get("baseline_estimado_m", "nan"))
            nota = (f"Puntos predichos por la red ({W}×{H}), modo {info.get('modo', '?')}, "
                    f"escala métrica propia (baseline estimado {b_est * 1000:.1f} mm)")
            if args.ajustar_baseline and np.isfinite(b_est) and b_est > 0:
                pts = pts * (B / b_est)
                nota += f"; reescalada ×{B / b_est:.3f} al baseline de {B * 1000:.1f} mm de los intrínsecos"
            guardar(par, modelo, etiqueta, pts.reshape(-1, 3)[m.reshape(-1)], rgb[m.reshape(-1)],
                    "m", nota, args, rng, manifest)

    with open(os.path.join(args.salida, "manifest.json"), "w") as fh:
        json.dump({"nubes": manifest, "intrinsecos": nota_k}, fh, ensure_ascii=False, indent=1)
    print(f"{len(manifest)} nubes -> {os.path.join(args.salida, 'manifest.json')}")


if __name__ == "__main__":
    main()
