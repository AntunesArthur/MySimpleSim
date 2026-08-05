"""
PonMetrics.py
=============
Espelha o padrao estatistico de Metrics.py (usado pela rede de nucleo):
acumula um valor escalar por rodada (round) em uma lista "_of_every_round",
e ao final do loop de rodadas de uma carga (load) calcula media + margem
de erro (IC 95%).

Convencao de nomes (igual ao resto do simulador): o nome do metodo
`calculate_final_<PREFIXO>_and_confidence_interval` deve bater com o
prefixo do CSV configurado em config.yaml -> logging.csv_prefixes,
pois o Main.py usa getattr() para encontrar o metodo certo.
"""

#Essa classe foi espelhada no padrao do Metrics.py
#o nome do metodo 'calculate_final_<PREFIXO>_and_confidence_intterval' deve bater com
#o prefixo do CSV configurado no yaml -> logging.csv_prefixes, pq o Main usa getattr()
#para encontrar o metodo certo

import numpy as np


class PonMetrics:

    def __init__(self):
        self.throughput_of_every_round: list = []   # Mbps
        self.cycle_time_of_every_round: list = []   # ms
        self.avg_wait_of_every_round: list = []     # ms
        self.idle_ratio_of_every_round: list = []   # %

    def calculate_end_of_simulation_round(self, olt, duration_s: float):
        """Chamado uma vez por rodada, apos o env.run() daquela rodada terminar."""
        throughput_mbps = (olt.total_bytes_rx * 8) / duration_s / 1e6

        avg_cycle_ms = (np.mean(olt.cycle_times) * 1000
                         if olt.cycle_times else 0.0)

        all_wait_times = [w for onu in olt.onus for w in onu.wait_times]
        avg_wait_ms = (np.mean(all_wait_times) * 1000
                        if all_wait_times else 0.0)

        idle_ratio_pct = (olt.idle_cycles / olt.cycle_count * 100
                           if olt.cycle_count else 0.0)

        self.throughput_of_every_round.append(throughput_mbps)
        self.cycle_time_of_every_round.append(avg_cycle_ms)
        self.avg_wait_of_every_round.append(avg_wait_ms)
        self.idle_ratio_of_every_round.append(idle_ratio_pct)

    def calculate_final_PONThroughput_and_confidence_interval(self):
        final = np.mean(self.throughput_of_every_round)
        confidence = self.calculate_margin_of_error(self.throughput_of_every_round)
        return final, confidence

    def calculate_final_PONCycleTime_and_confidence_interval(self):
        final = np.mean(self.cycle_time_of_every_round)
        confidence = self.calculate_margin_of_error(self.cycle_time_of_every_round)
        return final, confidence

    def calculate_final_PONAvgWait_and_confidence_interval(self):
        final = np.mean(self.avg_wait_of_every_round)
        confidence = self.calculate_margin_of_error(self.avg_wait_of_every_round)
        return final, confidence

    def calculate_final_PONIdleRatio_and_confidence_interval(self):
        final = np.mean(self.idle_ratio_of_every_round)
        confidence = self.calculate_margin_of_error(self.idle_ratio_of_every_round)
        return final, confidence

    def reset_roundwise_stats(self):
        #Nao ha acumuladores intra-rodada aqui (o PonNetwork inteiro e
        #recriado a cada rodada no Main.py), mas o metodo existe para
        #espelhar a mesma interface de Metrics.reset_roundwise_stats().
        pass

    @staticmethod
    def calculate_margin_of_error(sample):
        sample_mean = np.mean(sample)
        sample_std = np.std(sample, ddof=1) if len(sample) > 1 else 0.0
        n = len(sample)
        z = 1.96  #intervalo e confianca de  95%
        return z * (sample_std / np.sqrt(n)) if n > 0 else 0.0
