#!/bin/bash
# Uso: ./ejecutar.sh [puerto]
# Genera las nubes (si no existen) y sirve el visor en http://localhost:PUERTO
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
PUERTO="${1:-8000}"
PY="$DIR/../S2M2/.venv/bin/python"
[ -x "$PY" ] || PY=python3

if [ ! -f "$DIR/data/manifest.json" ]; then
	echo "Preparando nubes de puntos..."
	"$PY" "$DIR/preparar_nubes.py"
fi

echo "Visor en http://localhost:$PUERTO  (Ctrl+C para parar)"
( sleep 1; xdg-open "http://localhost:$PUERTO" >/dev/null 2>&1 || true ) &
cd "$DIR" && python3 -m http.server "$PUERTO" --bind 127.0.0.1
