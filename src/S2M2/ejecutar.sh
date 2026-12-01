#!/bin/bash
# Uso: ./ejecutar.sh imagen_izquierda imagen_derecha directorio_resultados [archivo_intrinsecos] [S|M|L|XL]
# Por defecto usa los intrínsecos de FoundationStereo (assets/K.txt) y el modelo XL.
set -e
if [ $# -lt 3 ]; then
	echo "Uso: ./ejecutar.sh imagen_izquierda imagen_derecha directorio_resultados [archivo_intrinsecos] [S|M|L|XL]"
	exit 1
fi
DIR="$(cd "$(dirname "$0")" && pwd)"
K="${4:-$DIR/../FoundationStereo/FoundationStereo-master/assets/K.txt}"
MODELO="${5:-XL}"
"$DIR/.venv/bin/python" "$DIR/run_s2m2.py" \
	--left_file "$1" \
	--right_file "$2" \
	--out_dir "$3" \
	--intrinsic_file "$K" \
	--model_type "$MODELO"
