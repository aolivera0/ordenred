"""Pruebas del código de E3 (ambigüedad) y E5 (escalabilidad). Dueños: rol 1 (código) y rol 7 (contrato)."""
import importlib.util
import math
import random
import sys
import unittest

from tests import FIXTURES, RAIZ
from ordenred.arbol import Arbol
from ordenred.cyk import ParserCYK
from ordenred.pcfg import PCFG


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "experimentos" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


e3 = _cargar("e3_ambiguedad")
e5 = _cargar("e5_escalabilidad")


def _arbol(etiqueta, lp):
    from ordenred.tokenizador import Token

    return Arbol(etiqueta, token=Token("x", "x", "PALABRA"), logprob=lp)


class TestRangoE3(unittest.TestCase):
    """El rango con empates rotos al azar (ver el docstring de e3_ambiguedad)."""

    def test_unico_primero(self):
        m = e3.medir_rango([_arbol("A", -1.0), _arbol("B", -2.0)], "(A x)")
        self.assertEqual((m["rango"], m["top1"], m["en_k"], m["rango_reciproco"]), (1.0, 1.0, True, 1.0))

    def test_segundo(self):
        m = e3.medir_rango([_arbol("A", -1.0), _arbol("B", -2.0)], "(B x)")
        self.assertEqual((m["rango"], m["top1"], m["rango_reciproco"]), (2.0, 0.0, 0.5))

    def test_empate_de_tres_en_cabeza(self):
        arboles = [_arbol("A", -1.0), _arbol("B", -1.0), _arbol("C", -1.0)]
        for oro in ("(A x)", "(B x)", "(C x)"):  # el orden en que llegan los empatados no importa
            m = e3.medir_rango(arboles, oro)
            self.assertAlmostEqual(m["top1"], 1 / 3)
            self.assertAlmostEqual(m["rango"], 2.0)
            self.assertAlmostEqual(m["rango_reciproco"], (1 + 1 / 2 + 1 / 3) / 3)

    def test_fuera_de_los_k(self):
        m = e3.medir_rango([_arbol("A", -1.0)], "(Z x)")
        self.assertEqual((m["rango"], m["top1"], m["en_k"], m["rango_reciproco"]), (None, 0.0, False, 0.0))


class TestE3(unittest.TestCase):
    def test_uniforme(self):
        u = e3.pcfg_uniforme(PCFG.desde_archivo(FIXTURES / "mini.pcfg"))
        sv = [r.prob for r in u.reglas if r.izq == "SV"]
        self.assertEqual(sv, [0.5, 0.5])

    def test_correr_fixtures(self):
        filas = e3.correr(0, {"fixtures": True})
        self.assertEqual({f["pcfg"] for f in filas}, {"aprendida", "uniforme"})
        self.assertTrue(all(f["tabla"] == "rango" and f["en_k"] for f in filas))
        self.assertTrue(all(0.0 <= f["top1"] <= 1.0 for f in filas))
        self.assertEqual(len({f["id"] for f in filas}), 4)  # las 4 órdenes ambiguas del mini corpus

    def test_bootstrap_depende_de_la_semilla(self):
        from ordenred.corpus import cargar_jsonl

        train = cargar_jsonl(FIXTURES / "mini_corpus.jsonl")
        probs = [sorted((r.izq, r.der, round(r.prob, 9)) for r in
                        e3.pcfg_aprendida(FIXTURES / "mini.pcfg", train, s, 0.5).reglas) for s in range(6)]
        self.assertGreater(len({tuple(p) for p in probs}), 1)
        self.assertEqual(probs[0], sorted((r.izq, r.der, round(r.prob, 9)) for r in
                                          e3.pcfg_aprendida(FIXTURES / "mini.pcfg", train, 0, 0.5).reglas))

    def test_sin_corpus_es_pendiente(self):
        from unittest import mock

        with mock.patch.object(e3, "DATOS", RAIZ / "no-existe"):
            with self.assertRaises(FileNotFoundError):
                e3.correr(0, {})


class TestE5(unittest.TestCase):
    def test_ordenes_validas_de_longitud_exacta(self):
        for juego, ruta in (("real", e5.GRAMATICA), ("mini", FIXTURES / "mini.pcfg")):
            parser = ParserCYK(PCFG.desde_archivo(ruta))
            for semilla in range(5):
                rng = random.Random(semilla)
                for n in (4, 5, 6, 7, 8, 13, 32):
                    with self.subTest(juego=juego, n=n, semilla=semilla):
                        terminales = e5.orden_de_longitud(n, rng, juego)
                        self.assertEqual(len(terminales), n)
                        self.assertTrue(parser.analizar(terminales, k=1))
        with self.assertRaises(ValueError):
            e5.orden_de_longitud(3, random.Random(0))

    def test_ampliar_no_cambia_el_resultado(self):
        base = PCFG.desde_archivo(FIXTURES / "mini.pcfg")
        grande = e5.ampliar(base, 4, random.Random(1))
        binarias = lambda g: sum(r.es_binaria for r in g.reglas)  # noqa: E731
        self.assertEqual(binarias(grande), 4 * binarias(base))
        terminales = e5.orden_de_longitud(12, random.Random(2), "mini")
        a = ParserCYK(base).analizar(terminales, k=3)
        b = ParserCYK(grande).analizar(terminales, k=3)
        self.assertEqual([str(x) for x in a], [str(x) for x in b])
        self.assertEqual([x.logprob for x in a], [x.logprob for x in b])

    def test_correr_fixtures(self):
        filas = e5.correr(0, {"fixtures": True, "repeticiones": 1})
        self.assertEqual(len(filas), 3 * 2)  # 3 longitudes × 2 factores
        self.assertTrue(all(f["tabla"] == "tiempos" and f["tiempo_ms"] > 0 and f["n_arboles"] == 1 for f in filas))
        self.assertEqual(sorted({f["reglas"] for f in filas})[1], 2 * sorted({f["reglas"] for f in filas})[0])


if __name__ == "__main__":
    unittest.main()
