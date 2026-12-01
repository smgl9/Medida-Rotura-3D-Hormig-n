#!/bin/bash
# Uso: ./ejecutar.sh imagen_izquierda imagen_derecha directorio_resultados [archivo_intrinsecos] [imagenes|calib|calib_pose]
# Sin archivo de intrínsecos usa solo las imágenes (el modelo estima K, poses y escala).
# Con archivo de intrínsecos el modo por defecto es calib_pose (K + baseline del par rectificado).
set -e
if [ $# -lt 3 ]; then
	echo "Uso: ./ejecutar.sh imagen_izquierda imagen_derecha directorio_resultados [archivo_intrinsecos] [imagenes|calib|calib_pose]"
	exit 1
fi
DIR="$(cd "$(dirname "$0")" && pwd)"
EXTRA=()
[ -n "$4" ] && EXTRA+=(--intrinsic_file "$4")
[ -n "$5" ] && EXTRA+=(--modo "$5")
"$DIR/.venv/bin/python" "$DIR/run_mapanything.py" \
	--left_file "$1" \
	--right_file "$2" \
	--out_dir "$3" \
	"${EXTRA[@]}"
