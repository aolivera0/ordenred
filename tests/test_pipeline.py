"""Pruebas del pipeline (C7). Dueño: rol 6.

Usan los módulos reales que ya existen (PCFG y CYK del rol 1, semántica y reglas del rol 2,
tokenizador del rol 5, NB, RL y HMM del rol 4) con la mini gramática y el mini corpus, y dobles
(tests/dobles.py) para lo que aún es stub (rol 3). `TestIntegracionReal` corre el pipeline sin
dobles y se salta mientras falte algún módulo o dato (corpus de producción, modelos o el corrector).
"""
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from tests import FIXTURES
from tests.dobles import (
    CorrectorDoble,
    componentes_dobles,
    config_fixtures,
    modelos_fixtures,
    tokenizar_doble,
)

from ordenred.pipeline import CONFIG_POR_OMISION, ETAPAS, Pipeline, Resultado, resolver_ruta
from ordenred.tokenizador import Token


class ConModelos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir_modelos = modelos_fixtures()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir_modelos, ignore_errors=True)

    def pipeline(self, componentes=None, **config):
        comp = componentes_dobles()
        comp.update(componentes or {})
        return Pipeline(config_fixtures(self.dir_modelos, **config), componentes=comp)


class TestFlujoCompleto(ConModelos):
    def test_orden_limpia_da_las_reglas_de_oro(self):
        r = self.pipeline().traducir("bloquea el ssh desde 10.0.0.0/8")
        self.assertIsInstance(r, Resultado)
        self.assertEqual([t.terminal for t in r.tokens], ["bloquea", "el", "ssh", "desde", "<CIDR>"])
        self.assertEqual(r.intencion, "BLOQUEAR")
        self.assertAlmostEqual(sum(r.prob_intencion.values()), 1.0, places=9)
        self.assertEqual(len(r.arboles), 2)  # ambigua: adjunción de «desde…»
        self.assertGreaterEqual(r.arboles[0].logprob, r.arboles[1].logprob)
        self.assertEqual(r.iptables, ["iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP"])
        self.assertEqual(r.acl, ["access-list 101 deny tcp 10.0.0.0 0.255.255.255 any eq 22"])
        self.assertTrue(any(a.startswith("orden ambigua") for a in r.advertencias))

    def test_las_hojas_llevan_los_tokens_reales(self):
        r = self.pipeline().traducir("bloquea el acceso a 10.0.0.5")
        from ordenred.arbol import hojas

        self.assertEqual([t.tipo for t in hojas(r.arboles[0])], ["PALABRA"] * 4 + ["IP"])

    def test_tiempos_por_etapa(self):
        p = self.pipeline(componentes={"corrector": CorrectorDoble({})}, usar_corrector=True)
        r = p.traducir("bloquea ssh")
        self.assertEqual(list(r.tiempos_ms), [e for e in ETAPAS if e != "etiquetar"])
        self.assertTrue(all(t >= 0 for t in r.tiempos_ms.values()))

    def test_k_limita_los_arboles(self):
        r = self.pipeline(k=1).traducir("permite el trafico hacia 192.168.1.10 por el puerto 80")
        self.assertEqual(len(r.arboles), 1)
        r = self.pipeline(k=5).traducir("permite el trafico hacia 192.168.1.10 por el puerto 80")
        self.assertEqual(len(r.arboles), 5)

    def test_clasificador_rl(self):
        r = self.pipeline(clasificador="rl").traducir("permite http desde 172.16.0.0/16")
        self.assertEqual(r.intencion, "PERMITIR")

    def test_pcfg_inicial_reproduce_el_fixture_del_cyk(self):
        r = self.pipeline(usar_pcfg_aprendida=False).traducir("bloquea el ssh desde 10.0.0.0/8")
        self.assertAlmostEqual(math.exp(r.arboles[0].logprob), 0.0001944, places=10)
        self.assertAlmostEqual(math.exp(r.arboles[1].logprob), 4.86e-05, places=10)


class TestCorrector(ConModelos):
    def test_correcciones_se_propagan(self):
        p = self.pipeline(componentes={"corrector": CorrectorDoble({"bloqea": "bloquea"}, -2.5)}, usar_corrector=True)
        r = p.traducir("bloqea ssh")
        self.assertEqual(r.correcciones, [("bloqea", "bloquea", -2.5)])
        self.assertEqual(r.tokens[0].forma, "bloquea")
        self.assertEqual(r.iptables, ["iptables -A INPUT -p tcp --dport 22 -j DROP"])

    def test_sin_corrector_no_corre_la_etapa(self):
        r = self.pipeline(usar_corrector=False).traducir("bloquea ssh")
        self.assertNotIn("corregir", r.tiempos_ms)


class TestAdvertencias(ConModelos):
    def test_palabra_desconocida_usa_el_hmm(self):
        r = self.pipeline(estricto=False).traducir("bloquea el telnet desde 10.0.0.0/8")  # el oráculo no la conoce
        self.assertEqual(r.etiquetas_unk, {2: "SERV"})
        self.assertTrue(r.arboles)
        self.assertTrue(any("telnet" in a and "HMM" in a for a in r.advertencias))
        self.assertIn("etiquetar", r.tiempos_ms)

    def test_sin_hmm_la_palabra_desconocida_deja_sin_analisis(self):
        r = self.pipeline(usar_hmm=False).traducir("bloquea el telnet desde 10.0.0.0/8")
        self.assertEqual(r.arboles, [])
        self.assertTrue(any("HMM desactivado" in a for a in r.advertencias))
        self.assertTrue(any(a.startswith("sin análisis") for a in r.advertencias))

    def test_sin_analisis(self):
        r = self.pipeline().traducir("desde bloquea")
        self.assertEqual((r.arboles, r.formas_logicas, r.iptables), ([], [], []))
        self.assertTrue(any(a.startswith("sin análisis") for a in r.advertencias))

    def test_intencion_y_arbol_no_coinciden(self):
        class SiemprePermitir:
            def predecir(self, tokens):
                return "PERMITIR", {"PERMITIR": 0.9, "BLOQUEAR": 0.1}

        r = self.pipeline(componentes={"clasificador": SiemprePermitir()}).traducir("bloquea ssh")
        self.assertTrue(any(a.startswith("intención y árbol no coinciden") for a in r.advertencias))
        self.assertEqual(r.iptables, ["iptables -A INPUT -p tcp --dport 22 -j DROP"])  # manda el árbol

    def test_terminal_especial_fuera_de_la_gramatica(self):
        def tokenizar(texto):
            return [Token("bloquea", "bloquea", "PALABRA"), Token("eth0", "eth0", "IFAZ")]

        r = self.pipeline(componentes={"tokenizar": tokenizar}, estricto=False).traducir("bloquea eth0")
        self.assertTrue(any("<IFAZ>" in a for a in r.advertencias))
        self.assertEqual(r.arboles, [])

    def test_orden_vacia(self):
        r = self.pipeline().traducir("   ")
        self.assertEqual(r.tokens, [])
        self.assertTrue(any("vacía" in a for a in r.advertencias))


class TestDegradacion(ConModelos):
    """Comportamiento de degradación cuando alguna etapa falla o falta un archivo."""

    def test_estricto_por_omision_propaga_el_stub(self):
        self.assertTrue(CONFIG_POR_OMISION["estricto"])

        class CorrectorStub:
            def corregir(self, _tokens):
                raise NotImplementedError("Rol 3 · Corrector.corregir")

        with self.assertRaises(NotImplementedError) as ctx:
            self.pipeline(componentes={"corrector": CorrectorStub()}, usar_corrector=True).traducir("bloquea ssh")
        self.assertIn("Rol 3", str(ctx.exception))

    def test_no_estricto_anota_la_etapa_pendiente(self):
        class CorrectorStub:
            def corregir(self, _tokens):
                raise NotImplementedError("Rol 3 · Corrector.corregir")

        r = self.pipeline(componentes={"corrector": CorrectorStub()}, usar_corrector=True, estricto=False).traducir(
            "bloquea ssh"
        )
        self.assertEqual([t.texto for t in r.tokens], ["bloquea", "ssh"])
        self.assertTrue(any("rol 3" in a for a in r.advertencias))

    def test_semantica_pendiente_conserva_los_arboles(self):
        # El rol 2 ya está en main; se inyectan stubs para comprobar que, si la
        # semántica falla, el pipeline conserva los árboles y la intención.
        class InterpreteStub:
            def interpretar(self, arbol):
                raise NotImplementedError("semántica")

        def stub(*_a, **_k):
            raise NotImplementedError("semántica")

        comp = componentes_dobles()
        comp["interprete"] = InterpreteStub()
        comp["a_iptables"] = stub
        comp["a_acl_cisco"] = stub
        p = Pipeline(config_fixtures(self.dir_modelos, estricto=False), componentes=comp)
        r = p.traducir("bloquea ssh")
        self.assertTrue(r.arboles)
        self.assertEqual(r.intencion, "BLOQUEAR")
        self.assertEqual(r.iptables, [])
        self.assertTrue(any("rol 2" in a for a in r.advertencias))

    def test_corrector_pendiente_no_detiene_el_pipeline(self):
        class CorrectorStub:
            def corregir(self, _tokens):
                raise NotImplementedError("Rol 3 · Corrector.corregir")

        r = self.pipeline(componentes={"corrector": CorrectorStub()}, usar_corrector=True, estricto=False).traducir(
            "bloquea ssh"
        )
        self.assertTrue(any("corregir" in a and "rol 3" in a for a in r.advertencias))
        self.assertEqual(r.iptables, ["iptables -A INPUT -p tcp --dport 22 -j DROP"])

    def test_modelo_sin_entrenar(self):
        vacio = tempfile.mkdtemp()
        try:
            cfg = config_fixtures(Path(vacio), estricto=False)
            r = Pipeline(cfg, componentes=componentes_dobles()).traducir("bloquea ssh")
            self.assertIsNone(r.intencion)
            self.assertTrue(any("entrenar" in a for a in r.advertencias))
            self.assertTrue(r.arboles)  # usa la gramática inicial: no hay pcfg.pcfg
        finally:
            shutil.rmtree(vacio)

    def test_el_error_de_carga_se_recuerda_y_recargar_lo_olvida(self):
        llamadas = []
        p = Pipeline({"estricto": False}, componentes={"tokenizar": tokenizar_doble})
        original = p._cargar_pcfg

        def contar():
            llamadas.append(1)
            return original()

        p._cargar_pcfg = contar
        p.traducir("bloquea ssh")
        p.traducir("bloquea ssh")
        self.assertEqual(len(llamadas), 1)  # la carga perezosa no se reintenta en cada orden
        p.recargar()
        p.traducir("bloquea ssh")
        self.assertEqual(len(llamadas), 2)


class TestConfiguracion(unittest.TestCase):
    def test_valida_la_configuracion(self):
        for malo in ({"k": 0}, {"clasificador": "svm"}, {"suavizado": "kn"}, {"numero_acl": 5}, {"opcion": 1}):
            with self.subTest(malo=malo), self.assertRaises(ValueError):
                Pipeline(malo)
        with self.assertRaises(ValueError):
            Pipeline(componentes={"lexer": object()})

    def test_rutas_relativas_a_la_raiz(self):
        self.assertTrue(resolver_ruta("tests/fixtures/mini.pcfg").is_file())
        self.assertEqual(resolver_ruta(FIXTURES), FIXTURES)


class TestEntrenamiento(unittest.TestCase):
    def test_entrenar_guarda_los_cuatro_modelos(self):
        d = tempfile.mkdtemp()
        try:
            from ordenred.entrenamiento import entrenar_modelos

            mensajes = []
            resumen = entrenar_modelos(FIXTURES / "mini_corpus.jsonl", d, FIXTURES / "mini.pcfg",
                                       tokenizar=tokenizar_doble, epocas_rl=50, informar=mensajes.append)
            self.assertEqual(resumen["errores"], {})
            self.assertEqual(sorted(Path(x).name for x in resumen["guardados"].values()),
                             ["hmm.json", "nb.json", "pcfg.pcfg", "rl.json"])
            self.assertEqual(resumen["n"], 5)
            self.assertTrue(mensajes)
        finally:
            shutil.rmtree(d)

    def test_falla_de_un_modelo_no_impide_los_demas(self):
        d = tempfile.mkdtemp()
        try:
            from ordenred.entrenamiento import entrenar_modelos

            resumen = entrenar_modelos(FIXTURES / "mini_corpus.jsonl", d, Path(d) / "no_existe.pcfg",
                                       tokenizar=tokenizar_doble, epocas_rl=50)
            self.assertEqual(list(resumen["errores"]), ["pcfg"])
            self.assertEqual(len(resumen["guardados"]), 3)
        finally:
            shutil.rmtree(d)


def _modulos_reales_listos() -> str | None:
    """None si el pipeline real puede correr de punta a punta; si no, el motivo para saltar la prueba."""
    p = Pipeline()
    for falta in (resolver_ruta(p.config["ruta_gramatica"]), resolver_ruta(p.config["ruta_objetos"]),
                  resolver_ruta(p.config["ruta_train"]), p.ruta_modelo("nb"), p.ruta_modelo("hmm")):
        if not Path(falta).is_file():
            return f"falta {falta}"
    try:
        p.traducir("bloquea el ssh desde 10.0.0.0/8")
    except NotImplementedError as e:
        return f"módulo pendiente: {e}"
    return None


class TestIntegracionReal(unittest.TestCase):
    """Sin dobles: tokenizador, corrector, gramática, semántica y reglas reales. Se salta si falta algo."""

    def setUp(self):
        motivo = _modulos_reales_listos()
        if motivo:
            self.skipTest(motivo)

    def test_orden_del_plan(self):
        r = Pipeline().traducir("bloquea el puerto 22 desde 10.0.0.0/8")
        self.assertEqual(r.intencion, "BLOQUEAR")
        self.assertTrue(r.arboles)
        self.assertEqual(r.iptables, ["iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP"])
        self.assertEqual(r.acl, ["access-list 101 deny tcp 10.0.0.0 0.255.255.255 any eq 22"])


if __name__ == "__main__":
    unittest.main()
