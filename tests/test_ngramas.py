"""Pruebas unitarias del modelo de n-gramas (M2a, rol 3)."""
from __future__ import annotations

import math
import unittest

from ordenred.ngramas import INICIO, SUAVIZADOS, UNK, ModeloNGramas


ORDENES_MINI = [
    ["bloquea", "el", "ssh"],
    ["bloquea", "el", "trafico"],
    ["permite", "el", "http"],
    ["permite", "el", "ssh"],
    ["rechaza", "el", "trafico"],
]


class TestModeloNGramas(unittest.TestCase):
    def test_validacion_inicial(self):
        with self.assertRaises(ValueError):
            ModeloNGramas(0)
        with self.assertRaises(ValueError):
            ModeloNGramas(2, suavizado="otro")
        with self.assertRaises(ValueError):
            ModeloNGramas(2, unidad="oracion")
        with self.assertRaises(ValueError):
            ModeloNGramas(2, umbral_unk=0)
        with self.assertRaises(ValueError):
            ModeloNGramas(2, descuento=1.0)

    def test_error_si_no_entrenado(self):
        m = ModeloNGramas(2)
        with self.assertRaises(RuntimeError):
            m.logprob(["bloquea", "ssh"])
        with self.assertRaises(RuntimeError):
            m.perplejidad([["bloquea", "ssh"]])
        with self.assertRaises(RuntimeError):
            m.ajustar_lambdas([["bloquea", "ssh"]])

    def test_distribuciones_suman_uno_en_los_tres_suavizados(self):
        contextos = [
            (),
            (INICIO,),
            ("bloquea",),
            ("el",),
            ("no_existe",),
            (INICIO, INICIO),
            ("bloquea", "el"),
            ("no_existe", "tampoco"),
        ]
        for n in (1, 2, 3):
            for suavizado in SUAVIZADOS:
                m = ModeloNGramas(n, suavizado=suavizado)
                m.entrenar(ORDENES_MINI)
                if suavizado == "interpolacion":
                    m.ajustar_lambdas(ORDENES_MINI[:2])
                for ctx in contextos:
                    if len(ctx) != n - 1:
                        continue
                    with self.subTest(n=n, suavizado=suavizado, ctx=ctx):
                        total = math.fsum(m.prob_condicional(w, ctx) for w in m.vocabulario)
                        self.assertAlmostEqual(total, 1.0, places=9)

    def test_laplace_calculo_exacto_a_mano(self):
        m = ModeloNGramas(2, suavizado="laplace")
        m.entrenar(ORDENES_MINI)
        # Vocabulario: {bloquea, el, ssh, trafico, permite, http, rechaza, </s>, <UNK>} -> |V| = 9
        self.assertEqual(len(m.vocabulario), 9)
        # Tras <s>: "bloquea" aparece 2 veces, total 5 secuencias -> (2 + 1) / (5 + 9) = 3/14
        self.assertAlmostEqual(m.prob_condicional("bloquea", (INICIO,)), 3 / 14, places=12)
        # Tras "el": "ssh" aparece 2 veces, total 5 -> (2 + 1) / (5 + 9) = 3/14
        self.assertAlmostEqual(m.prob_condicional("ssh", ("el",)), 3 / 14, places=12)
        # No visto tras "bloquea": "ssh" -> (0 + 1) / (2 + 9) = 1/11
        self.assertAlmostEqual(m.prob_condicional("ssh", ("bloquea",)), 1 / 11, places=12)

        esperado_lp = math.log(3 / 14) + math.log(6 / 14) + math.log(3 / 14) + math.log(3 / 11)
        # c(el | bloquea) = 2, c(bloquea) = 2 -> 3/11; c(ssh | el) = 2, c(el) = 5 -> 3/14; c(</s> | ssh) = 2, c(ssh) = 2 -> 3/11
        esperado_lp = math.log(3 / 14) + math.log(3 / 11) + math.log(3 / 14) + math.log(3 / 11)
        self.assertAlmostEqual(m.logprob(["bloquea", "el", "ssh"]), esperado_lp, places=12)

    def test_umbral_unk_y_palabras_desconocidas(self):
        # Con umbral_unk=2, palabras de frecuencia 1 ("permite"? no, freq 2; "http", "rechaza" freq 1) pasan a <UNK>
        m = ModeloNGramas(2, suavizado="interpolacion", umbral_unk=2)
        m.entrenar(ORDENES_MINI)
        self.assertNotIn("http", m.vocabulario_conocido)
        self.assertNotIn("rechaza", m.vocabulario_conocido)
        self.assertIn("ssh", m.vocabulario_conocido)
        self.assertGreater(m.prob_condicional(UNK, ("el",)), 0.0)
        lp_oov = m.logprob(["inventada", "el", "telnet"])
        self.assertTrue(math.isfinite(lp_oov))

    def test_interpolacion_mejora_o_iguala_perplejidad_en_dev(self):
        m = ModeloNGramas(3, suavizado="interpolacion")
        m.entrenar(ORDENES_MINI)
        pp_antes = m.perplejidad(ORDENES_MINI)
        m.ajustar_lambdas(ORDENES_MINI)
        pp_despues = m.perplejidad(ORDENES_MINI)
        self.assertAlmostEqual(sum(m.lambdas), 1.0, places=9)
        self.assertLessEqual(pp_despues, pp_antes + 1e-12)

    def test_modelo_de_caracteres(self):
        palabras = [list(w) for w in ["bloquea", "bloquear", "permite", "permitir", "ssh", "trafico"]]
        m = ModeloNGramas(3, suavizado="interpolacion", unidad="caracter")
        m.entrenar(palabras)
        m.ajustar_lambdas(palabras)
        # Palabra bien formada debe ser más probable que una cadena sin sentido de igual longitud
        self.assertGreater(m.logprob(list("bloquea")), m.logprob(list("xzqwkjv")))

    def test_perplejidad_relacion_con_logprob(self):
        m = ModeloNGramas(2, suavizado="backoff")
        m.entrenar(ORDENES_MINI)
        seqs = [["bloquea", "el", "ssh"], ["permite", "el", "http"]]
        total_lp = sum(m.logprob(s) for s in seqs)
        total_n = sum(len(s) + 1 for s in seqs)
        self.assertAlmostEqual(m.perplejidad(seqs), math.exp(-total_lp / total_n), places=12)


if __name__ == "__main__":
    unittest.main()
