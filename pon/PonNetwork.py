"""
PonNetwork.py
=============
Adaptacao do prototipo standalone (epon_simulation.py) para rodar como
um "mundo a parte" dentro do MySimpleSim: compartilha o mesmo
simpy.Environment() da rede de nucleo, mas nao toca no grafo
(TopologyBuilder) nem no Allocator.

Duas diferencas deliberadas em relacao ao prototipo standalone:

1. RNG local (nao global): o prototipo usava `random.seed(...)` e
   `np.random.seed(...)` globais. Aqui, cada ONU/OLT usa uma instancia
   propria de RNG (random.Random / np.random.default_rng). Isso evita
   que a PON interfira no estado global de aleatoriedade usado pelo
   Allocator do nucleo (que tambem re-semeia o RNG global varias vezes
   durante a alocacao) -- ponto critico para nao "interferir" na
   simulacao principal, como pedido.

2. Processos limitados por duration_s: o loop do OLT (`dba_process`) e
   o gerador de trafego de cada ONU (`_traffic_generator`) SO agendam
   um novo evento futuro enquanto `env.now < duration_s`. Isso e
   essencial porque o `env.run()` do Main.py e chamado sem `until=`
   (ele roda ate nao haver mais eventos futuros agendados, e termina
   quando o processo do nucleo -- `allocation_process` -- acaba).
   Sem esse limite, os `while True` originais do prototipo standalone
   fariam o env.run() nunca terminar.
"""

#Aqui fiz a adaptacao do projeto standalon para rodar à parte do simulador, compartilha
#o mesmo ambiente da rede do núcleo mas nao mexe no grafo nem no allocator

#As duas diferencas pro projeto standalone sao
"""
1. RNG local (nao global): o prototipo usava `random.seed(...)` e
   `np.random.seed(...)` globais. Aqui, cada ONU/OLT usa uma instancia
   propria de RNG (random.Random / np.random.default_rng). Isso evita
   que a PON interfira no estado global de aleatoriedade usado pelo
   Allocator do nucleo (que tambem re-semeia o RNG global varias vezes
   durante a alocacao) -- ponto critico para nao "interferir" na
   simulacao principal, como pedido.

2. Processos limitados por duration_s: o loop do OLT (`dba_process`) e
   o gerador de trafego de cada ONU (`_traffic_generator`) SO agendam
   um novo evento futuro enquanto `env.now < duration_s`. Isso e
   essencial porque o `env.run()` do Main.py e chamado sem `until=`
   (ele roda ate nao haver mais eventos futuros agendados, e termina
   quando o processo do nucleo -- `allocation_process` -- acaba).
   Sem esse limite, os `while True` originais do prototipo standalone
   fariam o env.run() nunca terminar.
"""

import numpy as np
import random
from dataclasses import dataclass
from typing import List

from pon.PonConfig import PonConfig


@dataclass
class Packet:
    onu_id: int
    size_bytes: int
    created_at: float


class ONU:
    """Optical Network Unit: gera trafego Poisson, mantem buffer, responde REPORT/GATE."""

    def __init__(self, env, cfg_dict: dict, config: PonConfig, rng: random.Random, log_prefix: str = "[PON]"):
        self.env = env
        self.id = cfg_dict["id"]
        self.distance_km = cfg_dict["distance_km"]
        self.mean_pkt_rate = cfg_dict["mean_packet_rate"]
        self.mean_pkt_size = cfg_dict["mean_packet_size"]
        self.service_class = cfg_dict["service_class"]
        self.config = config
        self.rng = rng
        self.log_prefix = log_prefix

        self.buffer: List[Packet] = []
        self.buffer_bytes = 0

        # Metricas por ONU
        self.total_pkts_generated = 0
        self.total_bytes_generated = 0
        self.total_bytes_sent = 0
        self.total_grants_received = 0
        self.grant_sizes: List[int] = []
        self.wait_times: List[float] = []

    def start(self):
        """Inicia o processo de geracao de trafego desta ONU no env compartilhado."""
        self.env.process(self._traffic_generator())

    def _traffic_generator(self):
        while self.env.now < self.config.duration_s:
            inter_arrival = self.rng.expovariate(self.mean_pkt_rate)
            yield self.env.timeout(inter_arrival)

            if self.env.now >= self.config.duration_s:
                break

            size = max(64, int(self.rng.expovariate(1 / self.mean_pkt_size)))
            size = min(size, 1500)

            pkt = Packet(onu_id=self.id, size_bytes=size, created_at=self.env.now)
            self.buffer.append(pkt)
            self.buffer_bytes += size
            self.total_pkts_generated += 1
            self.total_bytes_generated += size

            if self.config.verbose:
                print(f"  {self.log_prefix} [t={self.env.now*1000:.4f}ms] "
                      f"ONU-{self.id:02d} gerou pacote {size:>4}B  |  "
                      f"buffer={self.buffer_bytes}B ({len(self.buffer)} pkts)")

    def report(self) -> int:
        return self.buffer_bytes

    def transmit(self, granted_bytes: int) -> int:
        self.total_grants_received += 1
        self.grant_sizes.append(granted_bytes)

        sent = 0
        while self.buffer and sent + self.buffer[0].size_bytes <= granted_bytes:
            pkt = self.buffer.pop(0)
            wait = self.env.now - pkt.created_at
            self.wait_times.append(wait)
            sent += pkt.size_bytes
            self.buffer_bytes -= pkt.size_bytes
            self.total_bytes_sent += pkt.size_bytes

        return sent


class OLT:
    """Optical Line Terminal com DBA IPACT (Gated Service), polling round-robin."""

    def __init__(self, env, onus: List[ONU], config: PonConfig, log_prefix: str = "[PON]"):
        self.env = env
        self.onus = onus
        self.config = config
        self.log_prefix = log_prefix

        # Metricas globais do OLT
        self.cycle_count = 0
        self.cycle_times: List[float] = []
        self.total_bytes_rx = 0
        self.grants_issued: List[int] = []
        self.idle_cycles = 0

    def start(self):
        self.env.process(self._dba_process())

    def _dba_process(self):
        if self.config.verbose:
            print(f"\n{self.log_prefix} OLT iniciando DBA ({self.config.dba_algorithm}) | "
                  f"{len(self.onus)} ONUs | max_grant={self.config.max_grant_bytes}B")

        while self.env.now < self.config.duration_s:
            cycle_start = self.env.now
            cycle_bytes_rx = 0
            any_data = False

            for onu in self.onus:
                rtt = self.config.propagation_delay_s(onu.distance_km)

                #1. OLT envia POLL; aguarda ida ate a ONU
                yield self.env.timeout(rtt / 2)

                #2. ONU responde com REPORT
                reported = onu.report()

                #3. Calcula GRANT
                grant = min(reported, self.config.max_grant_bytes)

                if grant == 0:
                    yield self.env.timeout(self.config.guard_time_s)
                    continue

                any_data = True
                self.grants_issued.append(grant)

                #4. OLT envia GATE; aguarda volta ate a ONU
                yield self.env.timeout(rtt / 2)

                #5. ONU transmite
                bytes_sent = onu.transmit(grant)
                tx_time = self.config.tx_time_s(bytes_sent)

                yield self.env.timeout(tx_time)
                yield self.env.timeout(self.config.guard_time_s)

                cycle_bytes_rx += bytes_sent
                self.total_bytes_rx += bytes_sent

            cycle_time = self.env.now - cycle_start
            self.cycle_count += 1
            self.cycle_times.append(cycle_time)
            if not any_data:
                self.idle_cycles += 1

            if self.config.verbose:
                print(f"{self.log_prefix} ciclo {self.cycle_count:03d} "
                      f"duracao={cycle_time*1000:.4f}ms  rx={cycle_bytes_rx}B")


class PonNetwork:
    """
    Facade: monta ONUs + OLT a partir de um PonConfig e inicia os
    processos SimPy no env compartilhado. Nao chama env.run() -- quem
    controla o loop de eventos e o Main.py, que roda o env compartilhado
    com o restante da simulacao de nucleo.
    """

    def __init__(self, env, config: PonConfig, seed: int = None, log_prefix: str = "[PON]"):
        self.env = env
        self.config = config
        self.log_prefix = log_prefix

        effective_seed = seed if seed is not None else config.seed
        # RNG local, isolado do RNG global usado pelo Allocator do nucleo.
        master_rng = random.Random(effective_seed)

        self.onus: List[ONU] = [
            ONU(env, onu_cfg, config, random.Random(master_rng.random()), log_prefix)
            for onu_cfg in config.onus
        ]
        self.olt = OLT(env, self.onus, config, log_prefix)

    def start(self):
        """Agenda os processos da PON (ONUs + OLT) no env compartilhado."""
        for onu in self.onus:
            onu.start()
        self.olt.start()
