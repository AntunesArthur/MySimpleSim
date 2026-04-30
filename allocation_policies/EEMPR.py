class EEMPR:
    def __init__(self, matrix, demanded_slots):
        self.matrix = matrix
        self.demanded_slots = demanded_slots
        self.num_cores = len(matrix)
        self.num_slots = len(matrix[0])
        self.regions_to_return = {} 

    def execute_eempr(self):
        gaps = self.find_gaps()
        
        #classifica e ordena
        exact_fit, big_gaps, small_gaps = self.classify_and_sort_gaps(gaps)

        region_id = 1
        
        #Estratégia A: Exact Fit
        if exact_fit:
            #Pega o melhor exact fit
            chosen_gap = exact_fit[0]
            self.regions_to_return[region_id] = self.gap_to_coordinates(chosen_gap, self.demanded_slots)
            return

        # Estratégia B: Big Gaps
        if big_gaps:
            chosen_gap = big_gaps[0]
            self.regions_to_return[region_id] = self.gap_to_coordinates(chosen_gap, self.demanded_slots)
            return

        #Estratégia C: Multipath (Small Gaps
        multipath_coordinates = []
        slots_missing = self.demanded_slots
        
        for gap in small_gaps:
            if slots_missing <= 0:
                break
                
            slots_to_take = min(gap['size'], slots_missing)
            coords = self.gap_to_coordinates(gap, slots_to_take)
            multipath_coordinates.extend(coords)
            slots_missing -= slots_to_take

        if slots_missing <= 0:
            self.regions_to_return[region_id] = multipath_coordinates
        else:
            #Não conseguiu suprir a demanda nem juntando os small gaps
            #Retorna dicionário vazio = Bloqueio
            pass

    def output_dict(self):
        #Método final chamado pelo Allocator
        return self.regions_to_return

    def find_gaps(self):
        #Mesma lógica da resposta anterior
        gaps = []
        for c in range(self.num_cores):
            start = -1
            size = 0
            for s in range(self.num_slots):
                if self.matrix[c][s] == 0:
                    if size == 0: start = s
                    size += 1
                else:
                    if size > 0: gaps.append({'core': c, 'initial_slot': start, 'size': size})
                    size = 0
                    start = -1
            if size > 0: gaps.append({'core': c, 'initial_slot': start, 'size': size})
        return gaps

    def classify_and_sort_gaps(self, gaps):
        exact = []
        big = []
        small = []
        for g in gaps:
            if g['size'] == self.demanded_slots: exact.append(g)
            elif g['size'] > self.demanded_slots: big.append(g)
            else: small.append(g)


        exact.sort(key=lambda g: (g['core'], g['initial_slot']))
        big.sort(key=lambda g: (-g['size'], g['core'], g['initial_slot']))
        small.sort(key=lambda g: (-g['size'], g['core'], g['initial_slot']))
        
        return exact, big, small

    def gap_to_coordinates(self, gap, quantity):
        """Converte um dicionário gap em uma lista de tuplas (core, slot)"""
        coords = []
        for i in range(quantity):
            coords.append((gap['core'], gap['initial_slot'] + i))
        return coords
