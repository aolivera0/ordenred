"""Pruebas del escenario E2 (ruido tipográfico y perplejidad). Dueño: rol 3."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from unittest import mock

from tests import RAIZ

if str(RAIZ / "experimentos") not in sys.path:
    sys.path.insert(0, str(RAIZ / "experimentos"))


def _cargar(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "experimentos" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


e2 = _cargar("e2_ruido")


class TestE2(unittest.TestCase):
    def test_correr_fixtures_cumple_contrato(self):
        filas = e2.correr(0, {"fixtures": True})
        exactitud = [f for f in filas if f["tabla"] == "exactitud"]
        perplejidad = [f for f in filas if f["tabla"] == "perplejidad"]
        self.assertEqual(len(exactitud), len(e2.TASAS_RUIDO) * 2)
        self.assertEqual(len(perplejidad), len(e2.SUAVIZADOS))
        self.assertEqual({f["corrector"] for f in exactitud}, {"si", "no"})
        self.assertEqual({f["conjunto"] for f in perplejidad}, {"test"})
        for f in exactitud:
            self.assertTrue(0.0 <= f["exactitud_intencion"] <= 1.0)
            self.assertTrue(0.0 <= f["exactitud_regla"] <= 1.0)
        for f in perplejidad:
            self.assertGreater(f["perplejidad"], 1.0)

    def test_reproducible_por_semilla(self):
        a = e2.correr(3, {"fixtures": True, "tasas": (0.0, 0.1)})
        b = e2.correr(3, {"fixtures": True, "tasas": (0.0, 0.1)})
        self.assertEqual(a, b)

    def test_sin_corpus_lanza_file_not_found(self):
        with mock.patch.object(e2, "DATOS", RAIZ / "no-existe"):
            with self.assertRaises(FileNotFoundError):
                e2.correr(0, {})


if __name__ == "__main__":
    unittest.main()
