"""Pruebas unitarias del corrector ortográfico de canal ruidoso (M2b, rol 3)."""
from __future__ import annotations

import random
import unittest

from ordenred.corrector import (
    Corrector,
    distancia_damerau_levenshtein,
    logprob_edicion,
)
from ordenred.corpus import cargar_jsonl
from ordenred.entrenamiento import construir_corrector
from ordenred.ngramas import ModeloNGramas
from ordenred.pcfg import PCFG
from ordenred.tokenizador import Token, tokenizar
from tests import RAIZ

DATOS = RAIZ / "datos"
GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"


class TestDamerauLevenshtein(unittest.TestCase):
    def test_distancias_basicas(self):
        self.assertEqual(distancia_damerau_levenshtein("bloquea", "bloquea"), 0)
        self.assertEqual(distancia_damerau_levenshtein("", "ssh"), 3)
        self.assertEqual(distancia_damerau_levenshtein("ssh", ""), 3)
        self.assertEqual(distancia_damerau_levenshtein("bloqea", "bloquea"), 1)     # omisión
        self.assertEqual(distancia_damerau_levenshtein("blooquea", "bloquea"), 1)   # inserción
        self.assertEqual(distancia_damerau_levenshtein("vlpquea", "bloquea"), 2)    # 2 sustituciones
        self.assertEqual(distancia_damerau_levenshtein("bolquea", "bloquea"), 1)    # transposición

    def test_canal_prefiere_tecla_vecina_y_una_edicion(self):
        # Sustitución por tecla vecina ('v' vecina de 'b') > tecla lejana ('x')
        self.assertGreater(
            logprob_edicion("vloquea", "bloquea"),
            logprob_edicion("xloquea", "bloquea"),
        )
        # 1 transposición > 2 sustituciones
        self.assertGreater(
            logprob_edicion("bolquea", "bloquea"),
            logprob_edicion("xxoquea", "bloquea"),
        )


class TestCorrector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ordenes = [
            ["bloquea", "el", "ssh", "desde", "<CIDR>"],
            ["bloquea", "el", "trafico", "desde", "<IP>", "en", "<IFAZ>"],
            ["permite", "el", "http", "hacia", "<IP>"],
            ["permite", "el", "ssh", "por", "el", "puerto", "<NUM>"],
            ["rechaza", "el", "acceso", "desde", "la", "red", "de", "invitados"],
        ] * 5
        palabras = [list(w) for seq in ordenes for w in seq if not w.startswith("<")]
        vocab = {"bloquea", "el", "ssh", "trafico", "desde", "en", "permite", "http", "hacia", "por", "puerto", "rechaza", "acceso", "la", "red", "de", "invitados"}
        cls.lm_p = ModeloNGramas(3, suavizado="interpolacion", unidad="palabra")
        cls.lm_p.entrenar(ordenes)
        cls.lm_c = ModeloNGramas(3, suavizado="interpolacion", unidad="caracter")
        cls.lm_c.entrenar(palabras)
        cls.corrector = Corrector(vocab, cls.lm_p, cls.lm_c)

    def test_no_corrige_especiales_ni_palabras_validas(self):
        toks = tokenizar("bloquea el ssh desde 10.0.0.0/8 por el puerto 22 en eth0")
        corregidos, cambios = self.corrector.corregir(toks)
        self.assertEqual(cambios, [])
        self.assertEqual(corregidos, toks)

    def test_corrige_errores_comunes(self):
        toks = tokenizar("bloqea el shs desd 10.0.0.5")
        corregidos, cambios = self.corrector.corregir(toks)
        self.assertEqual([t.forma for t in corregidos], ["bloquea", "el", "ssh", "desde", "10.0.0.5"])
        self.assertEqual([(a, d) for a, d, _ in cambios], [("bloqea", "bloquea"), ("shs", "ssh"), ("desd", "desde")])

    def test_palabra_sin_candidatos_se_conserva_como_unk(self):
        toks = tokenizar("bloquea el proxy desde 10.0.0.5")
        corregidos, cambios = self.corrector.corregir(toks)
        self.assertEqual(cambios, [])
        self.assertEqual([t.forma for t in corregidos], ["bloquea", "el", "proxy", "desde", "10.0.0.5"])

    def test_desempate_por_contexto(self):
        # "la" vs "el": tras "desde", "la red" usa "la", "el ssh" usa "el"
        toks_a = tokenizar("rechaza el acceso desde lx red de invitados")
        corr_a, _ = self.corrector.corregir(toks_a)
        self.assertEqual(corr_a[4].forma, "la")


@unittest.skipUnless(
    (DATOS / "train.jsonl").is_file() and (DATOS / "dev.jsonl").is_file() and GRAMATICA.is_file(),
    "faltan datos/train.jsonl, datos/dev.jsonl o reglas.pcfg",
)
class TestCorrectorCorpusReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pcfg = PCFG.desde_archivo(GRAMATICA)
        cls.corrector = construir_corrector(
            DATOS / "train.jsonl",
            DATOS / "dev.jsonl",
            pcfg,
            tokenizar,
            suavizado="interpolacion",
            n=3,
        )
        cls.dev = cargar_jsonl(DATOS / "dev.jsonl")

    def test_no_altera_ordenes_limpias(self):
        falsos_positivos = 0
        total_palabras = 0
        for r in self.dev:
            toks = tokenizar(r["orden"])
            _, cambios = self.corrector.corregir(toks)
            falsos_positivos += len(cambios)
            total_palabras += sum(1 for t in toks if t.tipo == "PALABRA")
        tasa_fp = falsos_positivos / max(1, total_palabras)
        self.assertLessEqual(tasa_fp, 0.02, f"tasa de falsos positivos demasiado alta: {tasa_fp:.4f}")

    def test_recupera_al_menos_90_por_ciento_a_distancia_1(self):
        from datos.ruido import VECINOS_QWERTY

        rng = random.Random(2026)
        alteradas = 0
        recuperadas = 0
        for r in self.dev[:300]:
            toks = tokenizar(r["orden"])
            elegibles = [i for i, t in enumerate(toks) if t.tipo == "PALABRA" and len(t.forma) >= 3]
            if not elegibles:
                continue
            idx = rng.choice(elegibles)
            orig = toks[idx].forma
            pos = rng.randrange(len(orig))
            op = rng.choice(("omision", "sustitucion", "transposicion", "insercion"))
            if op == "omision":
                ruidosa = orig[:pos] + orig[pos + 1 :]
            elif op == "sustitucion":
                vecina = rng.choice(VECINOS_QWERTY.get(orig[pos], "aeiou"))
                ruidosa = orig[:pos] + vecina + orig[pos + 1 :]
            elif op == "insercion":
                vecina = rng.choice(VECINOS_QWERTY.get(orig[pos], "aeiou"))
                ruidosa = orig[:pos] + vecina + orig[pos:]
            else:
                j = pos if pos + 1 < len(orig) else pos - 1
                if orig[j] == orig[j + 1]:
                    continue
                ruidosa = orig[:j] + orig[j + 1] + orig[j] + orig[j + 2 :]
            if ruidosa in self.corrector.vocabulario:
                continue
            toks_r = list(toks)
            toks_r[idx] = Token(ruidosa, ruidosa, "PALABRA")
            corregidos, _ = self.corrector.corregir(toks_r)
            alteradas += 1
            if corregidos[idx].forma == orig:
                recuperadas += 1

        tasa = recuperadas / max(1, alteradas)
        self.assertGreaterEqual(tasa, 0.90, f"recuperación 1-edición en dev: {recuperadas}/{alteradas} = {tasa:.3f}")


if __name__ == "__main__":
    unittest.main()
