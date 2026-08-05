
#Le o XML da topologia PON e expoe os parametros com atributo assim como o Parser que
#utilizamos na rede de nucleo, feita a aprtir do prototipo do PON standalone

import xml.etree.ElementTree as ET
from typing import List, Dict


class PonConfig:
    """Le pon.xml e expoe os parametros como atributos."""

    def __init__(self, xml_path: str):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # --- Rede fisica ---
        net = root.find("network")
        self.network_name        = net.get("name")
        self.upstream_rate_bps   = float(net.get("upstream-rate-mbps"))   * 1e6
        self.downstream_rate_bps = float(net.get("downstream-rate-mbps")) * 1e6
        self.fiber_speed_kmps    = float(net.get("fiber-speed-kmps"))     # km/s

        # --- DBA ---
        dba = root.find("dba")
        self.dba_algorithm      = dba.get("algorithm")
        self.max_cycle_time_s   = float(dba.get("max-cycle-time-ms")) * 1e-3
        self.max_grant_bytes    = int(dba.get("max-grant-bytes"))
        self.guard_time_s       = float(dba.get("guard-time-us"))     * 1e-6

        # --- OLT ---
        olt = root.find("olt")
        self.olt_id               = int(olt.get("id"))
        self.feeder_distance_km   = float(olt.get("feeder-distance-km"))

        # --- ONUs ---
        self.onus: List[Dict] = []
        for onu_el in root.find("onus").findall("onu"):
            self.onus.append({
                "id"               : int(onu_el.get("id")),
                "distance_km"      : float(onu_el.get("distance-km")),
                "mean_packet_rate" : float(onu_el.get("mean-packet-rate")),
                "mean_packet_size" : float(onu_el.get("mean-packet-size")),
                "service_class"    : onu_el.get("service-class"),
            })


        # ---Simulacao ---
        #duration_s e um parametro fisico da amostra da PON que diz quanto tempo
        #de trafego observar por rodada e mora no xml. o seed e o verbose sao 
        #parametros de experimento e podem ser sobrescritos pelo Main.py por rodada
        #para reaproveitar o mesmo mecanismo de seed-por-rodada que a rede ed nucleo ja usa
        sim = root.find("simulation")
        self.duration_s = float(sim.get("duration-s"))
        self.seed       = int(sim.get("seed"))
        self.verbose    = sim.get("verbose", "true").lower() == "true"

    def override_seed(self, seed: int):
        self.seed = seed

    def override_verbose(self, verbose: bool):
        self.verbose = verbose

    def propagation_delay_s(self, onu_distance_km: float) -> float:
        """RTT de propagacao OLT <-> ONU (feeder + drop), em segundos."""
        total_km = self.feeder_distance_km + onu_distance_km
        one_way  = total_km / self.fiber_speed_kmps
        return 2 * one_way

    def tx_time_s(self, size_bytes: int) -> float:
        """Tempo para transmitir `size_bytes` a taxa upstream."""
        return (size_bytes * 8) / self.upstream_rate_bps
