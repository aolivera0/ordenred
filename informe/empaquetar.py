"""Arma el .zip de la entrega y copia el PDF con su nombre final. Dueño: rol 7.

    python3 informe/empaquetar.py            # desde la raíz del repositorio, tras compilar informe/main.pdf

Incluye todo lo que Git conoce (versionado o nuevo sin ignorar): código, pruebas, datos, gramática,
experimentos, resultados y figuras, UML, requirements.txt, Dockerfile; excluye lo ignorado (.venv/,
modelos/, cachés, auxiliares de LaTeX) y los documentos internos del grupo (EXCLUIR). El PDF va dentro del .zip y además se copia al lado para adjuntarlo.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PDF = RAIZ / "informe" / "main.pdf"
NOMBRE_PDF = "OrdenRed_informe.pdf"
ZIP = RAIZ / "OrdenRed_entrega.zip"
PREFIJO = "OrdenRed"
EXCLUIR = {
    "informe/ENTREGA.md",      # trae la tabla de datos personales
    "PLAN.md",                 # plan interno del grupo
    "DIVISION_DE_TRABAJO.md",  # tareas, cronograma y contratos internos
}  # documentos del grupo que no van al profesor


def archivos() -> list[str]:
    salida = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                            cwd=RAIZ, check=True, capture_output=True, text=True).stdout
    return sorted(r for r in salida.splitlines()
                  if (RAIZ / r).is_file() and r not in EXCLUIR and r not in (ZIP.name, NOMBRE_PDF))


def main() -> int:
    if not PDF.is_file():
        print("falta informe/main.pdf: compile antes con  cd informe && latexmk -pdf main.tex", file=sys.stderr)
        return 1
    rutas = archivos()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for r in rutas:
            z.write(RAIZ / r, f"{PREFIJO}/{r}")
        z.write(PDF, f"{PREFIJO}/{NOMBRE_PDF}")
    shutil.copyfile(PDF, RAIZ / NOMBRE_PDF)
    print(f"{ZIP.name}: {len(rutas) + 1} archivos, {ZIP.stat().st_size / 1e6:.1f} MB")
    print(f"{NOMBRE_PDF}: listo para adjuntar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
