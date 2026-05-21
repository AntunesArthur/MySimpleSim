import simpy
import queue

class ONU:
    """
    Optical Network Unit: Fica no cliente.
    Recebe tráfego do usuário, armazena em buffer e pede permissão à OLT para transmitir.
    """
    def __init__(self, env, onu_id):
        self.env = env
        self.onu_id = onu_id
        
        #se a rede estiver cheia os pacotes agurdam no buffer -
        self.buffer = queue.Queue()  
        self.report_size = 0  #Quantidade de bytes aguardando na fila

    def packet_arrival(self, packet_size):
        """Simula a chegada de tráfego do usuário na ONU"""
        self.buffer.put(packet_size)
        self.report_size += packet_size
        #print(f"[{self.env.now}] ONU {self.onu_id}: Tráfego recebido. Fila: {self.report_size} bytes")

    def transmit(self, granted_bytes):
        """Transmite dados para a OLT baseado na permissão (GRANT) recebida"""
        bytes_sent = 0
        while not self.buffer.empty() and bytes_sent < granted_bytes:
            packet_size = self.buffer.get()
            
            #se o pacote for maior que o restante do grant, 
            # em uma rede real ele seria fragmentado ou aguardaria o próximo cicl.o
            if bytes_sent + packet_size <= granted_bytes:
                bytes_sent += packet_size
                self.report_size -= packet_size
            else:
                #Devolve pro buffer se não couber no grant atual
                self.buffer.put(packet_size)
                break
                
        return bytes_sent


class OLT:
    """
    Optical Line Terminal: Fica na central
    Gerencia a banda (DBA) e dita quem pode falar e quando
    """
    def __init__(self, env, olt_id, upstream_capacity):
        self.env = env
        self.olt_id = olt_id
        self.onus = [] #lista de ONUs subordinadas a esta OLT
        self.upstream_capacity = upstream_capacity #ex: 1 slots
        
        #tempo de ciclo do DBA (Dynamic Bandwidth Allocation), ex: 2 milissegundos
        self.cycle_time = 0.002 

    def register_onu(self, onu):
        """Conecta uma ONU a esta OLT (passando logicamente pelo splitter)."""
        self.onus.append(onu)

    def dba_process(self):
        """
        Processo SimPy: O coração do EPON
        Roda em loop contínuo distribuindo a banda entre as ONUs
        """
        while True:
            #1.Leitura dos REPORTs: Descobre o que cada ONU precisa
            requests = {onu.onu_id: onu.report_size for onu in self.onus}

            #2 Algoritmo DBA: Decide quanto cada um ganha (GATE/GRANT)
            grants = self.calculate_grants(requests)

            #3 Fase de Transmissão (Upstream)
            total_transmitted = 0
            for onu in self.onus:
                if grants[onu.onu_id] > 0:
                    bytes_transmitted = onu.transmit(grants[onu.onu_id])
                    total_transmitted += bytes_transmitted
            
            #conectando ao módulo de métrica?
            self.metrics.add_epon_throughput(total_transmitted)

            #Aguarda o próximo ciclo para distribuir banda novamente
            yield self.env.timeout(self.cycle_time)

    def calculate_grants(self, requests):
        """
        Lógica de alocação de banda.
        Aqui entram algoritmos famosos de EPON como o IPACT
        Abaixo, um exemplo simples de TDM Fixo (Divisão Igualitária):
        """
        grants = {}
        #Divide a capacidade pelo número de ONUs
        equal_share = self.upstream_capacity / max(1, len(self.onus)) 
        
        for onu_id, req_size in requests.items():
            #A ONU ganha o que pediu, limitado à sua cota máxima justa
            grants[onu_id] = min(req_size, equal_share) 
            
        return grants


class PassiveSplitter:
    """
    Abstração do elemento físico (Splitter 1:N).
    No código lógico, ele atua mais como um "Nó Mudo" na topologia.
    """
    def __init__(self, split_ratio=32):
        self.split_ratio = split_ratio
        #Como é passivo, não tem processo SimPy. Serve apenas para
        #validar se a OLT não está tentando conectar mais ONUs do que a física permite