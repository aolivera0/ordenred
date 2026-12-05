"""Pruebas de iptables y ACL (rol 2). El oráculo de las órdenes cortas es mini_corpus.jsonl."""
import unittest

from tests import FIXTURES
from ordenred.corpus import cargar_jsonl
from ordenred.generador_reglas import a_acl_cisco, a_iptables
from ordenred.semantica import FormaLogica

CORPUS = cargar_jsonl(FIXTURES / "mini_corpus.jsonl")


def _fl(*args, **kwargs) -> FormaLogica:
    return FormaLogica(*args, **kwargs)


class TestIptables(unittest.TestCase):
    def test_el_mini_corpus_sale_igual(self):
        for registro in CORPUS:
            with self.subTest(orden=registro["orden"]):
                formas = [FormaLogica.desde_dict(d) for d in registro["formas_logicas"]]
                self.assertEqual(a_iptables(formas), registro["iptables"])

    def test_vacio(self):
        self.assertEqual(a_iptables([]), [])

    def test_rango_interfaz_cadena_y_rechazo(self):
        rango = _fl("BLOQUEAR", "tcp", puerto_destino=(1000, 2000), puerto_origen=(20, 21))
        self.assertEqual(
            a_iptables([rango]),
            ["iptables -A INPUT -p tcp --sport 20:21 --dport 1000:2000 -j DROP"],
        )
        con_interfaz = _fl("BLOQUEAR", "tcp", puerto_destino=(22, 22), interfaz="eth0", cadena="OUTPUT")
        self.assertEqual(
            a_iptables([con_interfaz]),
            ["iptables -A OUTPUT -p tcp --dport 22 -i eth0 -j DROP"],
        )
        self.assertEqual(
            a_iptables([_fl("RECHAZAR", "tcp", origen="10.0.0.0/8", puerto_destino=(22, 22))]),
            ["iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j REJECT"],
        )

    def test_limitar_redirigir_eliminar_y_listar(self):
        self.assertEqual(
            a_iptables([_fl("LIMITAR", "tcp", puerto_destino=(22, 22), tasa="10/minute")]),
            ["iptables -A INPUT -p tcp --dport 22 -m limit --limit 10/minute -j ACCEPT"],
        )
        self.assertEqual(
            a_iptables([_fl("REDIRIGIR", "tcp", puerto_destino=(80, 80), redirigir_a="192.168.1.10:8080")]),
            ["iptables -t nat -A PREROUTING -p tcp --dport 80 -j DNAT --to-destination 192.168.1.10:8080"],
        )
        self.assertEqual(
            a_iptables([_fl("ELIMINAR", "tcp", puerto_destino=(22, 22))]),
            ["iptables -D INPUT -p tcp --dport 22"],
        )
        self.assertEqual(a_iptables([_fl("LISTAR", cadena="FORWARD")]), ["iptables -L FORWARD"])

    def test_icmp_sin_puerto_y_puerto_sin_transporte(self):
        self.assertEqual(
            a_iptables([_fl("BLOQUEAR", "icmp")]),
            ["iptables -A INPUT -p icmp -j DROP"],
        )
        with self.assertRaises(ValueError):
            a_iptables([_fl("BLOQUEAR", "icmp", puerto_destino=(8, 8))])
        with self.assertRaises(ValueError):
            a_iptables([_fl("LIMITAR")])
        with self.assertRaises(ValueError):
            a_iptables([_fl("REDIRIGIR", "tcp")])


class TestAclCisco(unittest.TestCase):
    def test_el_mini_corpus_sale_igual(self):
        for registro in CORPUS:
            with self.subTest(orden=registro["orden"]):
                formas = [FormaLogica.desde_dict(d) for d in registro["formas_logicas"]]
                self.assertEqual(a_acl_cisco(formas), registro["acl"])

    def test_vacio_y_numero(self):
        self.assertEqual(a_acl_cisco([]), [])
        linea = a_acl_cisco([_fl("PERMITIR")], numero=110)[0]
        self.assertTrue(linea.startswith("access-list 110 permit ip any any"))

    def test_wildcard_de_cada_prefijo(self):
        # El wildcard sale solo del prefijo. /32 no se abrevia a «host»: eso es para la IP sin barra.
        casos = {
            "10.0.0.0/8": "10.0.0.0 0.255.255.255",
            "172.16.0.0/16": "172.16.0.0 0.0.255.255",
            "192.168.50.0/24": "192.168.50.0 0.0.0.255",
            "10.1.2.3/32": "10.1.2.3 0.0.0.0",
            "0.0.0.0/0": "0.0.0.0 255.255.255.255",
            "172.16.0.0/12": "172.16.0.0 0.15.255.255",
        }
        for cidr, extremo in casos.items():
            with self.subTest(cidr=cidr):
                self.assertEqual(
                    a_acl_cisco([_fl("BLOQUEAR", origen=cidr)]),
                    [f"access-list 101 deny ip {extremo} any"],
                )
        self.assertEqual(
            a_acl_cisco([_fl("BLOQUEAR", origen="10.1.2.3")]),
            ["access-list 101 deny ip host 10.1.2.3 any"],
        )

    def test_rango_puerto_de_origen_e_icmp(self):
        self.assertEqual(
            a_acl_cisco([_fl("BLOQUEAR", "udp", puerto_origen=(1000, 2000), puerto_destino=(53, 53))]),
            ["access-list 101 deny udp any range 1000 2000 any eq 53"],
        )
        self.assertEqual(
            a_acl_cisco([_fl("BLOQUEAR", "icmp", origen="172.16.0.0/16")]),
            ["access-list 101 deny icmp 172.16.0.0 0.0.255.255 any"],
        )

    def test_acciones_sin_equivalente(self):
        formas = [
            _fl("LIMITAR", tasa="10/second"),
            _fl("REDIRIGIR", redirigir_a="10.0.0.5"),
            _fl("LISTAR"),
            _fl("ELIMINAR"),
        ]
        self.assertEqual(
            a_acl_cisco(formas),
            [
                "! no soportado en ACL: LIMITAR",
                "! no soportado en ACL: REDIRIGIR",
                "! no soportado en ACL: LISTAR",
                "! no soportado en ACL: ELIMINAR",
            ],
        )

    def test_rechazar_es_deny(self):
        self.assertEqual(
            a_acl_cisco([_fl("RECHAZAR", "tcp", destino="10.0.0.5", puerto_destino=(22, 22))]),
            ["access-list 101 deny tcp any host 10.0.0.5 eq 22"],
        )


if __name__ == "__main__":
    unittest.main()
