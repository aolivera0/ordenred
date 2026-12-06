"""Pruebas del ejecutor de escenarios, las figuras y el sorteo de la sustentación. Dueño: rol 7."""
import contextlib
import importlib.util
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import FIXTURES, RAIZ
from ordenred.corpus import cargar_jsonl

sys.path.insert(0, str(RAIZ / "experimentos"))


def _cargar(nombre: str, ruta: Path):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo  # los dataclass del módulo buscan su módulo en sys.modules
    spec.loader.exec_module(modulo)
    return modulo


runner = _cargar("runner", RAIZ / "experimentos" / "runner.py")
sorteo = _cargar("sorteo", RAIZ / "informe" / "sustentacion" / "sorteo.py")

try:
    import matplotlib  # noqa: F401

    HAY_MATPLOTLIB = True
except ImportError:
    HAY_MATPLOTLIB = False

MINI = cargar_jsonl(FIXTURES / "mini_corpus.jsonl")


class PipelinePerfecto:
    """Devuelve el oro del mini corpus; sirve para probar E1 sin el pipeline del rol 6."""

    def __init__(self, falla_en: str | None = None, excepcion=ValueError):
        from tests.test_metricas import resultado_de_oro

        self._oro = {r["orden"]: resultado_de_oro(r) for r in MINI}
        self._falla_en, self._excepcion = falla_en, excepcion

    def traducir(self, texto):
        if texto == self._falla_en:
            raise self._excepcion("falla a propósito")
        return self._oro[texto]


def _silencio():
    return contextlib.redirect_stdout(io.StringIO())


class TestE1(unittest.TestCase):
    def test_pipeline_perfecto(self):
        filas = runner.correr("E1", [0, 1, 2], {"fixtures": True, "pipeline": PipelinePerfecto()})
        self.assertEqual(len(filas), len(MINI))  # determinista: una sola corrida aunque se pidan 3 semillas
        res = runner.resumir("E1", filas)["ordenes"]
        por_metrica = {f["metrica"]: f for f in res}
        for m in ("intencion_ok", "arbol_ok", "formas_logicas_ok", "iptables_ok", "acl_ok"):
            self.assertEqual(por_metrica[m]["media"], 1.0)
            self.assertEqual(por_metrica[m]["ic_sup"], 1.0)
            self.assertLess(por_metrica[m]["ic_inf"], 1.0)  # Wilson con n = 5
        self.assertEqual(por_metrica["sin_analisis"]["media"], 0.0)

    def test_una_orden_que_rompe_cuenta_como_fallo(self):
        pipeline = PipelinePerfecto(falla_en=MINI[2]["orden"])
        filas = runner.correr("E1", [0], {"fixtures": True, "pipeline": pipeline})
        rota = next(f for f in filas if f["id"] == MINI[2]["id"])
        self.assertFalse(rota["iptables_ok"])
        self.assertTrue(rota["sin_analisis"])
        self.assertIn("ValueError", rota["error"])
        media = {f["metrica"]: f["media"] for f in runner.resumir("E1", filas)["ordenes"]}
        self.assertAlmostEqual(media["iptables_ok"], 4 / 5)

    def test_pipeline_sin_implementar_es_pendiente(self):
        pipeline = PipelinePerfecto(falla_en=MINI[0]["orden"], excepcion=NotImplementedError)
        with self.assertRaises(runner.EscenarioPendiente):
            runner.correr("E1", [0], {"fixtures": True, "pipeline": pipeline})

    def test_sin_datos_es_pendiente(self):
        with mock.patch.object(runner, "DATOS", Path(tempfile.gettempdir()) / "no-existe-ordenred"):
            with self.assertRaises(runner.EscenarioPendiente):
                runner.correr("E1", [0], {"pipeline": PipelinePerfecto()})

    def test_sin_humano_corre_solo_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "test.jsonl").write_text((FIXTURES / "mini_corpus.jsonl").read_text(encoding="utf-8"),
                                                  encoding="utf-8")
            with mock.patch.object(runner, "DATOS", Path(tmp)), contextlib.redirect_stderr(io.StringIO()) as err:
                filas = runner.correr("E1", [0], {"pipeline": PipelinePerfecto()})
        self.assertEqual({f["conjunto"] for f in filas}, {"test"})
        self.assertEqual(len(filas), len(MINI))
        self.assertIn("humano.jsonl", err.getvalue())


class TestE4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.filas = runner.correr("E4", [0, 1], {"fixtures": True, "epocas_rl": 200})
        cls.resumen = runner.resumir("E4", cls.filas)

    def test_tablas_y_semillas(self):
        self.assertEqual({f["tabla"] for f in self.filas}, {"curvas", "hmm_unk", "confusion"})
        self.assertEqual({f["semilla"] for f in self.filas}, {0, 1})
        curvas = [f for f in self.resumen["curvas"] if f["metrica"] == "exactitud"]
        self.assertEqual(len(curvas), 8)  # 2 modelos × 4 fracciones
        self.assertTrue(all(f["n"] == 2 for f in curvas))

    def test_guardar_y_figuras(self):
        with tempfile.TemporaryDirectory() as tmp:
            rutas = runner.guardar("E4", self.filas, self.resumen, Path(tmp))
            self.assertEqual(len(rutas), 6)
            crudas = runner.leer_csv(Path(tmp) / "e4_curvas.csv")
            self.assertNotIn("tabla", crudas[0])
            self.assertEqual(len(crudas), len([f for f in self.filas if f["tabla"] == "curvas"]))
            resumen = runner.leer_csv(Path(tmp) / "e4_curvas_resumen.csv")
            self.assertEqual(list(resumen[0])[:3], ["modelo", "fraccion", "metrica"])
            if not HAY_MATPLOTLIB:
                self.skipTest("matplotlib no está instalado")
            import figuras

            hechas = figuras.generar("E4", Path(tmp), Path(tmp) / "fig")
            self.assertEqual(sorted(p.name for p in hechas if p.suffix == ".pdf"),
                             ["e4_confusion.pdf", "e4_curvas.pdf", "e4_hmm_desconocidas.pdf"])
            self.assertTrue(all(p.stat().st_size > 0 for p in hechas))


MODULOS = (("E2", "e2_ruido"), ("E3", "e3_ambiguedad"), ("E5", "e5_escalabilidad"))


class TestContrato(unittest.TestCase):
    """Un escenario entregado debe cumplir el contrato de PROTOCOLOS.md; si no, es un error y no un pendiente."""

    def test_modulos_entregados_corren_con_fixtures(self):
        for clave, modulo in MODULOS:
            if not (RAIZ / "experimentos" / f"{modulo}.py").is_file():
                continue
            with self.subTest(clave=clave):
                filas = runner.correr(clave, [0, 1], {"fixtures": True, "repeticiones": 1})
                resumen = runner.resumir(clave, filas)
                for nombre, tabla in runner.ESCENARIOS[clave].tablas.items():
                    metricas = {f["metrica"] for f in resumen[nombre]}
                    self.assertEqual(metricas, set(tabla.metricas))
                    self.assertTrue(all(f["n"] == 2 for f in resumen[nombre]))

    def test_modulo_sin_correr(self):
        with mock.patch.object(runner, "_cargar_modulo", return_value=object()):
            with self.assertRaises(runner.ContratoIncumplido):
                runner.correr("E3", [0], {"fixtures": True})
            with _silencio(), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(runner.main(["E3", "--fixtures"]), 1)
            self.assertIn("ERROR de contrato", err.getvalue())

    def test_filas_sin_las_columnas_del_contrato(self):
        malas = [
            [],
            [{"tabla": "otra", "pcfg": "uniforme"}],
            [{"tabla": "rango", "pcfg": "uniforme", "top1": 1.0}],  # faltan en_k y rango_reciproco
        ]
        for filas in malas:
            falso = mock.Mock(correr=mock.Mock(return_value=filas))
            with self.subTest(filas=filas), mock.patch.object(runner, "_cargar_modulo", return_value=falso):
                with self.assertRaises(runner.ContratoIncumplido):
                    runner.correr("E3", [0])


class TestRegistro(unittest.TestCase):
    def test_escenarios_de_modulo_pendientes(self):
        for clave, modulo in MODULOS:
            if (RAIZ / "experimentos" / f"{modulo}.py").is_file():
                continue  # ya lo entregó su dueño
            with self.subTest(clave=clave), self.assertRaises(runner.EscenarioPendiente):
                runner.correr(clave, [0])

    def test_ninguna_tabla_usa_columnas_reservadas(self):
        import estadistica

        for esc in runner.ESCENARIOS.values():
            for nombre, tabla in esc.tablas.items():
                self.assertFalse(set(tabla.por) & estadistica.RESERVADAS, f"{esc.clave}.{nombre}")

    def test_promedio_por_semilla(self):
        # E3: dos semillas con 4 y 2 órdenes; el IC se calcula sobre las 2 medias, no sobre las 6 órdenes
        filas = ([{"tabla": "rango", "pcfg": "aprendida", "semilla": 0, "top1": v, "en_k": True,
                   "rango_reciproco": 1.0 if v else 0.5} for v in (True, True, True, False)]
                 + [{"tabla": "rango", "pcfg": "aprendida", "semilla": 1, "top1": v, "en_k": True,
                     "rango_reciproco": 1.0 if v else 0.5} for v in (True, False)])
        top1 = next(f for f in runner.resumir("E3", filas)["rango"] if f["metrica"] == "top1")
        self.assertEqual(top1["n"], 2)
        self.assertAlmostEqual(top1["media"], (0.75 + 0.5) / 2)

    def test_semillas_vacias(self):
        with self.assertRaises(ValueError):
            runner.correr("E4", [], {"fixtures": True})

    def test_cli(self):
        with _silencio() as salida:
            self.assertEqual(runner.main(["--listar"]), 0)
        self.assertIn("E4", salida.getvalue())
        pendientes = [c for c, m in (("E2", "e2_ruido"), ("E3", "e3_ambiguedad"), ("E5", "e5_escalabilidad"))
                      if not (RAIZ / "experimentos" / f"{m}.py").is_file()]
        if pendientes:
            with _silencio(), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(runner.main(pendientes), 2)  # todos pendientes → código 2
            self.assertIn("pendiente", err.getvalue())
        with tempfile.TemporaryDirectory() as tmp, _silencio():
            self.assertEqual(runner.main(["e4", "--fixtures", "--semillas", "1", "--epocas-rl", "50",
                                          "--salida", tmp]), 0)
            self.assertTrue((Path(tmp) / "e4_hmm_unk_resumen.csv").is_file())


@unittest.skipUnless(HAY_MATPLOTLIB, "matplotlib no está instalado")
class TestFiguras(unittest.TestCase):
    """Las figuras de E1, E2, E3 y E5 con resúmenes sintéticos que siguen los contratos de PROTOCOLOS.md."""

    def _resumir_y_dibujar(self, clave, filas):
        import figuras

        with tempfile.TemporaryDirectory() as tmp:
            runner.guardar(clave, filas, runner.resumir(clave, filas), Path(tmp))
            return sorted(p.name for p in figuras.generar(clave, Path(tmp), Path(tmp) / "fig") if p.suffix == ".pdf")

    def test_e1(self):
        filas = [{"tabla": "ordenes", "conjunto": c, "id": i, "intencion_ok": True, "arbol_ok": i % 3 > 0,
                  "formas_logicas_ok": i % 3 > 0, "iptables_ok": i % 3 > 0, "acl_ok": i % 3 > 0,
                  "sin_analisis": i % 3 == 0} for c in ("test", "humano") for i in range(9)]
        self.assertEqual(self._resumir_y_dibujar("E1", filas), ["e1_niveles.pdf"])

    def test_e2(self):
        filas = [{"tabla": "exactitud", "tasa_ruido": t, "corrector": c, "semilla": s,
                  "exactitud_intencion": 0.9 - t, "exactitud_regla": 0.85 - t * (1 if c == "si" else 3) + s / 100}
                 for t in (0, 0.1, 0.2) for c in ("si", "no") for s in range(3)]
        filas += [{"tabla": "perplejidad", "suavizado": z, "conjunto": "test", "semilla": s, "perplejidad": p + s}
                  for z, p in (("laplace", 60), ("backoff", 25), ("interpolacion", 21)) for s in range(3)]
        self.assertEqual(self._resumir_y_dibujar("E2", filas), ["e2_perplejidad.pdf", "e2_ruido.pdf"])

    def test_e3(self):
        filas = [{"tabla": "rango", "pcfg": p, "semilla": s, "top1": (i + s) % 4 > 0, "en_k": True,
                  "rango_reciproco": 1.0 if (i + s) % 4 > 0 else 0.5}
                 for p in ("aprendida", "uniforme") for s in range(3) for i in range(8)]
        self.assertEqual(self._resumir_y_dibujar("E3", filas), ["e3_rango.pdf"])

    def test_e5_y_pendiente(self):
        import figuras

        filas = [{"tabla": "tiempos", "longitud": n, "reglas": g, "semilla": s,
                  "tiempo_ms": 1e-3 * g * n ** 3 * (1 + s / 100)}
                 for n in (4, 8, 16) for g in (100, 200) for s in range(3)]
        self.assertEqual(self._resumir_y_dibujar("E5", filas), ["e5_tiempos.pdf"])
        self.assertAlmostEqual(figuras.pendiente_loglog([2, 4, 8], [3 * 8, 3 * 64, 3 * 512]), 3.0)
        self.assertTrue(math.isnan(figuras.pendiente_loglog([2], [1])))

    def test_escenario_sin_figuras(self):
        import figuras

        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(figuras.generar("E9", Path(tmp), Path(tmp)), [])
            self.assertEqual(figuras.generar("E4", Path(tmp), Path(tmp)), [])  # sin CSV, sin figuras


class TestSorteo(unittest.TestCase):
    def test_nadie_saca_su_ejercicio_ni_repite(self):
        for semilla in range(30):
            for por_persona in (1, 2, 3):
                asignacion = sorteo.sortear(semilla, por_persona)
                self.assertEqual(set(asignacion), set(sorteo.INTEGRANTES))
                for rol, ejercicios in asignacion.items():
                    self.assertEqual(len(ejercicios), por_persona)
                    self.assertEqual(len({e[0] for e in ejercicios}), por_persona)
                    self.assertTrue(all(e[2] != rol for e in ejercicios))

    def test_reproducible_y_parejo(self):
        self.assertEqual(sorteo.sortear(20261205, 2), sorteo.sortear(20261205, 2))
        usos = {}
        for ejercicios in sorteo.sortear(7, 1).values():
            for e in ejercicios:
                usos[e[0]] = usos.get(e[0], 0) + 1
        self.assertEqual(max(usos.values()), 1)  # 7 personas, 10 ejercicios: ninguno se repite


if __name__ == "__main__":
    unittest.main()
