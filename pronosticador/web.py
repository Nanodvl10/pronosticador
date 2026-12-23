"""Genera la página (un único HTML con los datos dentro) y el JSON."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

PLANTILLA = Path(__file__).with_name("plantilla.html")
EQUIPACIONES = Path(__file__).with_name("equipaciones.json")
ESTATICO = Path(__file__).with_name("estatico")


def escribir(datos: dict, carpeta: str | Path) -> Path:
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(datos, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (carpeta / "datos.json").write_text(txt, encoding="utf-8")
    html = PLANTILLA.read_text(encoding="utf-8").replace("__EQUIPACIONES__", json.dumps(json.loads(EQUIPACIONES.read_text(encoding="utf-8")), ensure_ascii=False, separators=(",", ":"))).replace("__DATOS__", txt.replace("<", "\\u003c"))
    (carpeta / "index.html").write_text(html, encoding="utf-8")
    for f in ESTATICO.iterdir():
        shutil.copy(f, carpeta / f.name)
    return carpeta / "index.html"
