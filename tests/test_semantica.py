"""Pruebas del intérprete y de la forma lógica (rol 2).

Cada orden de mini_corpus.jsonl se interpreta desde su árbol de oro y se compara
con formas_logicas, iptables y acl. El resto cubre coordinación, contradicción,
objetos que no están en la tabla y los complementos que el mini corpus no trae.
"""
import re
import unittest

from tests import FIXTURES, RAIZ
from ordenred.arbol import desde_corchetes
from ordenred.corpus import cargar_jsonl
from ordenred.generador_reglas import a_acl_cisco, a_iptables
from ordenred.objetos import TablaObjetos
from ordenred.semantica import ACCIONES, VERBOS_ACCION, FormaLogica, Interprete

CORPUS = cargar_jsonl(FIXTURES / "mini_corpus.jsonl")
GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"
OBJETOS = RAIZ / "src" / "ordenred" / "gramatica" / "objetos.json"


class TestFormaLogicaLegible(unittest.TestCase):
    def test_omite_los_valores_por_omision(self):
        self.assertEqual(FormaLogica("BLOQUEAR").a_logica(), "Bloquear(x)")
        self.assertEqual(
            FormaLogica("BLOQUEAR", "tcp", origen="10.0.0.0/8", puerto_destino=(22, 22)).a_logica(),
            "Bloquear(x) ∧ Origen(x, 10.0.0.0/8) ∧ Puerto(x, 22) ∧ Proto(x, tcp)",
        )

    def test_escribe_el_resto_de_los_predicados(self):
        forma = FormaLogica(
            "LIMITAR",
            "tcp",
            origen="10.0.0.0/8",
            destino="192.168.1.10",
            puerto_destino=(80, 80),
            puerto_origen=(1000, 2000),
            cadena="FORWARD",
            interfaz="eth0",
            tasa="10/minute",
        )
        self.assertEqual(
            forma.a_logica(),
            "Limitar(x) ∧ Origen(x, 10.0.0.0/8) ∧ Destino(x, 192.168.1.10) "
            "∧ Puerto(x, 80) ∧ PuertoOrigen(x, 1000-2000) ∧ Proto(x, tcp) "
            "∧ Cadena(x, FORWARD) ∧ Interfaz(x, eth0) ∧ Tasa(x, 10/minute)",
        )
        self.assertEqual(
            FormaLogica("REDIRIGIR", redirigir_a="192.168.1.10:8080").a_logica(),
            "Redirigir(x) ∧ RedirigirA(x, 192.168.1.10:8080)",
        )


class TestInterprete(unittest.TestCase):
    def setUp(self):
        self.mini = TablaObjetos.desde_archivo(str(FIXTURES / "mini_objetos.json"))
        self.completo = TablaObjetos.desde_archivo(str(OBJETOS))

    def _formas(self, arbol: str, tabla: TablaObjetos | None = None) -> list[FormaLogica]:
        return Interprete(tabla or self.mini).interpretar(desde_corchetes(arbol))

    def test_mini_corpus_arbol_forma_iptables_y_acl(self):
        for registro in CORPUS:
            with self.subTest(orden=registro["orden"]):
                obtenidas = self._formas(registro["arbol"])
                esperadas = [FormaLogica.desde_dict(d) for d in registro["formas_logicas"]]
                self.assertEqual(obtenidas, esperadas)
                self.assertEqual(a_iptables(obtenidas), registro["iptables"])
                self.assertEqual(a_acl_cisco(obtenidas), registro["acl"])
                self.assertEqual(a_iptables(esperadas), registro["iptables"])
                self.assertEqual(a_acl_cisco(esperadas), registro["acl"])

    def test_la_primera_orden_tiene_la_forma_logica_del_ejemplo(self):
        formas = self._formas(CORPUS[0]["arbol"])
        self.assertEqual(
            formas[0].a_logica(),
            "Bloquear(x) ∧ Origen(x, 10.0.0.0/8) ∧ Puerto(x, 22) ∧ Proto(x, tcp)",
        )

    def test_coordinacion_reparte_el_origen(self):
        solo = self._formas(
            "(S (SV (VACC permite) (SN (SN (SERV http)) (SNC (CONJ y) (SN (SERV ssh))))))"
        )
        self.assertEqual(
            [(f.accion, f.puerto_destino) for f in solo],
            [("PERMITIR", (80, 80)), ("PERMITIR", (22, 22))],
        )
        con_origen = self._formas(
            "(S (SV (SV (VACC bloquea) (SN (SN (SERV http)) (SNC (CONJ y) (SN (SERV ssh))))) "
            "(SP (PORIG desde) (SN (DIR 10.0.0.0/8)))))"
        )
        self.assertEqual(len(con_origen), 2)
        self.assertTrue(all(f.origen == "10.0.0.0/8" and f.accion == "BLOQUEAR" for f in con_origen))
        self.assertEqual([f.puerto_destino for f in con_origen], [(80, 80), (22, 22)])

    def test_red_con_nombre_compuesto_y_simple(self):
        compuesto = self._formas(
            "(S (SV (VACC bloquea) (SN (DET el) (NUC (NHOST servidor) (NOMBRE web)))))"
        )
        self.assertEqual(compuesto[0].destino, "10.0.0.10")
        self.assertEqual(compuesto[0].protocolo, "any")
        invitados = self._formas(
            "(S (SV (SV (VACC bloquea) (SN (SERV ssh))) "
            "(SP (PORIG desde) (SN (DET la) (NUC (NRED red) (NOMC (PREP de) (NOMBRE invitados)))))))"
        )
        self.assertEqual(invitados[0].origen, "192.168.50.0/24")
        self.assertEqual(invitados[0].puerto_destino, (22, 22))

    def test_rango_puerto_de_origen_tasa_redireccion_cadena_e_interfaz(self):
        rango = self._formas(
            "(S (SV (SV (VACC bloquea) (SN (PROTO tcp))) "
            "(SP (PPUERTO por) (SN (NPUERTO puertos) (RANGO 1000:2000)))))"
        )
        self.assertEqual(rango[0].puerto_destino, (1000, 2000))
        self.assertEqual(
            a_iptables(rango),
            ["iptables -A INPUT -p tcp --dport 1000:2000 -j DROP"],
        )
        self.assertEqual(
            a_acl_cisco(rango),
            ["access-list 101 deny tcp any any range 1000 2000"],
        )
        origen = self._formas(
            "(S (SV (SV (VACC bloquea) (SN (PROTO udp))) "
            "(SP (PORIG desde) (SN (DET el) (NUC (NPUERTO puerto) (NUMERO 1000))))))"
        )
        self.assertEqual(origen[0].puerto_origen, (1000, 1000))
        self.assertIsNone(origen[0].puerto_destino)
        tasa = self._formas(
            "(S (SV (SV (VACC limita) (SN (DET el) (NUC (SERV ssh)))) "
            "(SP (PDEST a) (LIM (CANT (NUMERO 10) (NTRAF conexiones)) "
            "(TASA (PPUERTO por) (NTIEMPO minuto))))))"
        )
        self.assertEqual(tasa[0].tasa, "10/minute")
        self.assertEqual(tasa[0].puerto_destino, (22, 22))
        self.assertEqual(
            a_iptables(tasa),
            ["iptables -A INPUT -p tcp --dport 22 -m limit --limit 10/minute -j ACCEPT"],
        )
        self.assertEqual(a_acl_cisco(tasa), ["! no soportado en ACL: LIMITAR"])
        redir = self._formas(
            "(S (SV (SV (VACC redirige) (SN (SERV http))) "
            "(SP (PDEST hacia) (SN (DIR 192.168.1.10)))))"
        )
        self.assertEqual(redir[0].redirigir_a, "192.168.1.10")
        self.assertIsNone(redir[0].destino)
        self.assertEqual(redir[0].puerto_destino, (80, 80))
        self.assertEqual(
            a_iptables(redir),
            ["iptables -t nat -A PREROUTING -p tcp --dport 80 -j DNAT --to-destination 192.168.1.10"],
        )
        cadena = self._formas(
            "(S (SV (VACC lista) (SN (DET la) (NUC (NCADENA cadena) (CADENA forward)))))"
        )
        self.assertEqual(cadena[0].a_logica(), "Listar(x) ∧ Cadena(x, FORWARD)")
        self.assertEqual(a_iptables(cadena), ["iptables -L FORWARD"])
        saliente = self._formas(
            "(S (SV (VACC bloquea) (SN (DET el) (NUC (NUC (SERV ssh)) (ADJ saliente)))))"
        )
        self.assertEqual(saliente[0].cadena, "OUTPUT")
        interfaz = self._formas(
            "(S (SV (SV (VACC bloquea) (SN (SERV ssh))) (SP (PEN en) (SN (IFAZ eth0)))))"
        )
        self.assertEqual(interfaz[0].interfaz, "eth0")
        self.assertEqual(
            a_iptables(interfaz),
            ["iptables -A INPUT -p tcp --dport 22 -i eth0 -j DROP"],
        )

    def test_ping_no_lleva_puerto_y_tcp_por_omision(self):
        ping = self._formas("(S (SV (VACC bloquea) (SN (SERV ping))))")
        self.assertEqual(ping[0].protocolo, "icmp")
        self.assertIsNone(ping[0].puerto_destino)
        self.assertEqual(a_iptables(ping), ["iptables -A INPUT -p icmp -j DROP"])
        self.assertEqual(a_acl_cisco(ping), ["access-list 101 deny icmp any any"])
        # «por el puerto 80» no nombra el protocolo: el mini corpus lo anota como tcp.
        puerto = self._formas(
            "(S (SV (SV (VACC permite) (SN (DET el) (NUC (NTRAF trafico)))) "
            "(SP (PPUERTO por) (SN (DET el) (NUC (NPUERTO puerto) (NUMERO 443))))))"
        )
        self.assertEqual(puerto[0].protocolo, "tcp")
        self.assertEqual(puerto[0].puerto_destino, (443, 443))

    def test_contradiccion_y_objeto_inexistente(self):
        with self.assertRaises(ValueError) as tcp_ping:
            self._formas("(S (SV (VACC bloquea) (NUC (SERV ping) (PROTO tcp))))")
        self.assertIn("ping", str(tcp_ping.exception))
        self.assertIn("tcp", str(tcp_ping.exception))
        with self.assertRaises(ValueError) as puerto_ping:
            self._formas(
                "(S (SV (SV (VACC bloquea) (SN (SERV ping))) "
                "(SP (PPUERTO por) (SN (NPUERTO puerto) (NUMERO 80)))))"
            )
        self.assertIn("puerto", str(puerto_ping.exception))
        with self.assertRaises(ValueError) as origenes:
            self._formas(
                "(S (SV (SV (SV (VACC bloquea) (SN (SERV ssh))) "
                "(SP (PORIG desde) (SN (DIR 10.0.0.0/8)))) "
                "(SP (PORIG desde) (SN (DIR 192.168.0.0/16)))))"
            )
        self.assertIn("origen", str(origenes.exception))
        with self.assertRaises(ValueError) as servicio:
            self._formas("(S (SV (VACC bloquea) (SN (SERV smtp))))")
        self.assertIn("smtp", str(servicio.exception))
        with self.assertRaises(ValueError) as red:
            self._formas(
                "(S (SV (VACC bloquea) (SN (DET la) (NUC (NRED red) "
                "(NOMC (PREP de) (NOMBRE narnia))))))"
            )
        self.assertIn("narnia", str(red.exception))
        with self.assertRaises(ValueError):
            self._formas("(S (SV (VACC limita)))")
        with self.assertRaises(ValueError):
            self._formas("(S (SV (VACC redirige)))")
        with self.assertRaises(ValueError) as verbo:
            self._formas("(S (SV (VACC inventado)))")
        self.assertIn("desconocido", str(verbo.exception))

    def test_los_verbos_del_lexico_tienen_accion(self):
        patron = re.compile(r'^VACC\s+->\s+"([^"]+)"')
        palabras = set()
        for linea in GRAMATICA.read_text(encoding="utf-8").splitlines():
            coincidencia = patron.match(linea.split("#")[0].strip())
            if coincidencia:
                palabras.add(coincidencia.group(1))
        self.assertEqual(set(VERBOS_ACCION), palabras)
        self.assertTrue(set(VERBOS_ACCION.values()) <= set(ACCIONES))
        # La tabla completa también sabe resolver un nombre que el fixture mini no trae solo.
        red = self._formas(
            "(S (SV (VACC bloquea) (SN (DET la) (NUC (NRED red) (NOMC (PREP de) (NOMBRE dmz))))))",
            self.completo,
        )
        self.assertEqual(red[0].destino, "192.168.100.0/24")


if __name__ == "__main__":
    unittest.main()
