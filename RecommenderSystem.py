"""
RecommenderSystem.py - Student Template for Image Recommendation System

This class implements the recommendation system for Phase 2 and Phase 3 of the project.
It uses CLIP embeddings to find similar images and generate transition paths.

IMPORTANT NOTES FOR STUDENTS:
- Fill in the methods below with your own implementation
- Keep the method signatures exactly as shown (parameters and return types)
- You can add helper methods if needed
- The cosine_similarity function is provided for your convenience


Phases:
- Phase 2: find_similar_images() - Find k most similar images
- Phase 3: find_transition_prompts() - Find path connecting two images
"""

import json
from datetime import datetime
import os
import math
import time
import random
import heapq
from operator import mul, add
from itertools import repeat

# producte escalar rapid (math.sumprod existeix a partir de Python 3.12)
PRODUCTE_RAPID = getattr(math, "sumprod", None)

# Fase 2: index per grups (k-means)
NUM_GRUPS = 100
ITERACIONS_KMEANS = 4
GRUPS_A_MIRAR = 3          # grups mes propers on busquem candidats
VEINS_PRECALCULATS = 10    # veins que es guarden per cada imatge

# Fase 3: dues imatges estan connectades si la seva similitud arriba al
# llindar. El pes de l'aresta es 1 - similitud i el cami es el de pes minim.
LLINDAR_ARESTA = 0.70
# seguretat: si construir el graf tarda mes d'aixo (des del constructor),
# paro i la resta d'arestes es calculen (exactes) durant les consultes
# nomes per a les imatges que visita el Dijkstra. Limit de Gradescope: 600 s
TEMPS_MAXIM_GRAF = 520


class Gallery:
    """Minimal result container: find_similar_images() must return an object
    with an `images` attribute holding the list of UUIDs (you can also use your
    own Gallery class, as long as it has `images`)."""

    def __init__(self):
        self.gallery_name = ""
        self.description = ""
        self.created_date = datetime.now().strftime("%Y-%m-%d")
        self.images = []


class RecommenderSystem:
    """
    Recommender system for finding similar images and generating transition paths.

    Attributes:
        
        vectors_path: Path to the JSON file containing CLIP vectors
    """

    def __init__(self, vectors_path: str, image_data=None, image_id=None):
        """
        Initialize the recommender system by loading CLIP vectors.

        Args:
            vectors_path: Path to JSON file with CLIP embeddings
                         Format: {"vectors": {"uuid": {"image_embedding": [...], "text_embedding": [...] or None}, ...}}
            image_data: (Optional) ImageData instance from Phase 1 for metadata access
            image_id: (Optional) ImageID instance from Phase 1 for UUID mapping
        """
        self.moment_inici = time.time()
        self.vectors_path = vectors_path
        self.image_data = image_data
        self.image_id = image_id

        with open(vectors_path, "r", encoding="utf-8") as fitxer:
            dades = json.load(fitxer)["vectors"]

        # nomes guardo l'image_embedding (es el que avaluen la Fase 2 i la 3)
        self.vectors = {}
        for clau, valor in dades.items():
            if valor.get("image_embedding"):
                self.vectors[clau] = valor["image_embedding"]
        dades = None

        # prompt de cada imatge. Les claus dels vectors son el nom del
        # fitxer sense .png, aixi que faig la conversio amb el filename
        self.prompts = {}
        if image_data is not None:
            for uuid_intern in image_data.get_uuids():
                fitxer_imatge = image_data.get_filename(uuid_intern)
                text = image_data.get_prompt(uuid_intern)
                if fitxer_imatge and text and text != "None":
                    nom = os.path.splitext(os.path.basename(str(fitxer_imatge)))[0]
                    self.prompts[nom] = text

        self.grups = []                  # llista de llistes de claus
        self.centres = []                # vector central de cada grup
        self.similituds_centres = {}     # clau -> similitud amb cada centre
        self.veins_precalculats = {}     # Fase 2: clau -> [claus ordenades]
        self.nodes_amb_prompt = []       # Fase 3: [(clau, vector)]
        # Fase 3: graf. Per cada node, diccionari vei -> pes amb les arestes
        # inserides de mes curta a mes llarga (els diccionaris guarden l'ordre)
        self.dic_graf = {}
        self.graf_complet = False
        self.ordre_nodes = []            # Fase 3: claus en l'ordre del graf
        self.posicio_node = {}           # Fase 3: clau -> posicio
        self.files_fetes = 0             # Fase 3: files del graf acabades
        self.completats_tard = set()     # Fase 3: nodes acabats a les consultes

        # TODO: Load vectors from JSON file
        # Structure should be: self.vectors = {uuid: {image_embedding: [...], text_embedding: [...]}}
        pass

    def preprocess(self):
        """
        Preprocess and prepare data structures for efficient queries.

        This method is called once before running Phase 2/3 queries.
        Use it to build indexes or prepare other data structures
        that will speed up similarity computations.

        """
        # 1: normalitzo els vectors, aixi el cosinus es nomes el producte escalar
        for clau in self.vectors:
            self.vectors[clau] = self._normalitzar(self.vectors[clau])

        # 2: agrupo les imatges amb k-means (index per no comparar amb totes)
        self._kmeans(NUM_GRUPS, ITERACIONS_KMEANS)

        # 3: Fase 2, precalculo les veines de totes les imatges
        for clau in self.vectors:
            candidats = self._candidats(clau, GRUPS_A_MIRAR)
            millors = heapq.nlargest(VEINS_PRECALCULATS, candidats)
            self.veins_precalculats[clau] = [vei for similitud, vei in millors]
        self.similituds_centres = {}

        # 4: Fase 3, graf complet entre les imatges amb prompt
        self.nodes_amb_prompt = [(clau, self.vectors[clau])
                                 for clau in self.prompts if clau in self.vectors]
        self._construir_graf()

        # TODO: Implement preprocessing
        pass


    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        """
        Compute cosine similarity between two vectors.

        Cosine similarity measures the angle between vectors:
        - 1.0 = identical direction (very similar)
        - 0.0 = perpendicular (not related)
        - -1.0 = opposite direction (very different)

        Args:
            vec_a: First vector (list of floats)
            vec_b: Second vector (list of floats)

        Returns:
            float: Cosine similarity score between -1.0 and 1.0

        Formula:
            similarity = (a · b) / (||a|| * ||b||)
            where · is dot product and ||a|| is the magnitude (norm) of vector a

        Implementation tips:
        - Handle edge cases: empty vectors, zero norms
        """
        # Calculate dot product
        dot = sum(a * b for a, b in zip(vec_a, vec_b))

        # Calculate magnitudes (norms)
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5

        # Return similarity (handle division by zero)
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    # ---------------------------------------------------------------
    # Metodes auxiliars
    # ---------------------------------------------------------------

    @staticmethod
    def _dot(vec_a, vec_b):
        if PRODUCTE_RAPID is not None:
            return PRODUCTE_RAPID(vec_a, vec_b)
        return sum(map(mul, vec_a, vec_b))

    @staticmethod
    def _similituds(vec, altres_vectors):
        # producte escalar d'un vector amb una llista de vectors
        if PRODUCTE_RAPID is not None:
            return list(map(PRODUCTE_RAPID, repeat(vec), altres_vectors))
        return [sum(map(mul, vec, altre)) for altre in altres_vectors]

    def _normalitzar(self, vec):
        norma = self._dot(vec, vec) ** 0.5
        if norma == 0:
            return list(vec)
        return [component / norma for component in vec]

    def _kmeans(self, num_grups, iteracions):
        claus = list(self.vectors.keys())
        if not claus:
            return
        num_grups = min(num_grups, len(claus))
        random.seed(0)
        self.centres = [self.vectors[clau] for clau in random.sample(claus, num_grups)]

        for iteracio in range(iteracions):
            darrera = (iteracio == iteracions - 1)
            # assigno cada imatge al centre mes proper
            self.grups = [[] for _ in range(num_grups)]
            for clau in claus:
                similituds = self._similituds(self.vectors[clau], self.centres)
                millor_grup = max(range(num_grups), key=similituds.__getitem__)
                self.grups[millor_grup].append(clau)
                if darrera:
                    # les guardo per no tornar-les a calcular al pas 3
                    self.similituds_centres[clau] = similituds

            # recalculo els centres com la mitjana del grup
            if darrera:
                break
            for grup in range(num_grups):
                if not self.grups[grup]:
                    continue
                suma = [0.0] * len(self.centres[grup])
                for clau in self.grups[grup]:
                    suma = list(map(add, suma, self.vectors[clau]))
                self.centres[grup] = self._normalitzar(suma)

    def _candidats(self, clau, grups_a_mirar):
        # [(similitud, clau)] de les imatges dels grups mes propers
        vec = self.vectors[clau]
        similituds = self.similituds_centres.get(clau)
        if similituds is None:
            similituds = self._similituds(vec, self.centres)
        millors_grups = heapq.nlargest(grups_a_mirar, range(len(similituds)),
                                       key=similituds.__getitem__)
        candidats = []
        for grup in millors_grups:
            altres = [altra for altra in self.grups[grup] if altra != clau]
            similituds_grup = self._similituds(vec, [self.vectors[altra] for altra in altres])
            candidats.extend(zip(similituds_grup, altres))
        return candidats

    def _construir_graf(self):
        # comparo cada parell d'imatges amb prompt una sola vegada i guardo
        # l'aresta (als dos sentits) si la similitud passa del llindar
        claus = [clau for clau, vec in self.nodes_amb_prompt]
        vectors = [vec for clau, vec in self.nodes_amb_prompt]
        self.ordre_nodes = claus
        self.posicio_node = {clau: posicio for posicio, clau in enumerate(claus)}
        arestes_de = {clau: [] for clau in claus}
        total = len(claus)
        self.files_fetes = 0
        for posicio in range(total - 1):
            if time.time() - self.moment_inici > TEMPS_MAXIM_GRAF:
                break
            clau = claus[posicio]
            similituds = self._similituds(vectors[posicio], vectors[posicio + 1:])
            arestes = arestes_de[clau]
            for desplacament, similitud in enumerate(similituds):
                if similitud > LLINDAR_ARESTA:
                    vei = claus[posicio + 1 + desplacament]
                    # max per si la similitud surt 1.0000001 (imatges repetides)
                    pes = max(0.0, 1.0 - similitud)
                    arestes.append((pes, vei))
                    arestes_de[vei].append((pes, clau))
            self.files_fetes = posicio + 1
        if self.files_fetes >= total - 1:
            self.files_fetes = total
        self.graf_complet = (self.files_fetes >= total)

        # passo a llistes ordenades per pes (de mes curta a mes llarga) + diccionari
        for clau in claus:
            self._guardar_arestes(clau, arestes_de.pop(clau))

    def _guardar_arestes(self, clau, arestes):
        arestes.sort()
        self.dic_graf[clau] = {vei: pes for pes, vei in arestes}

    def _completar_node(self, clau):
        # si el preprocess no va acabar totes les files, al node li falten
        # les arestes cap als nodes de les files no fetes: les calculo ara
        if self.posicio_node[clau] < self.files_fetes or clau in self.completats_tard:
            return
        vec = self.vectors[clau]
        pendents = self.ordre_nodes[self.files_fetes:]
        similituds = self._similituds(vec, [self.vectors[altra] for altra in pendents])
        arestes = [(pes, vei) for vei, pes in self.dic_graf[clau].items()]
        for similitud, altra in zip(similituds, pendents):
            if similitud > LLINDAR_ARESTA and altra != clau:
                arestes.append((max(0.0, 1.0 - similitud), altra))
        self._guardar_arestes(clau, arestes)
        self.completats_tard.add(clau)

    def _afegir_extrem(self, clau, altre_extrem, tocats):
        # un extrem sense prompt no es al graf: l'afegeixo nomes per a
        # aquesta consulta (tocats guarda que cal desfer despres)
        vec = self.vectors[clau]
        claus = [altra for altra, vec_altra in self.nodes_amb_prompt]
        similituds = self._similituds(vec, [vec_altra for altra, vec_altra in self.nodes_amb_prompt])
        arestes = [(max(0.0, 1.0 - similitud), altra)
                   for similitud, altra in zip(similituds, claus)
                   if similitud > LLINDAR_ARESTA and altra != clau]
        if altre_extrem in self.dic_graf and altre_extrem not in self.posicio_node:
            # l'altre extrem tampoc te prompt i ja s'ha afegit
            similitud = self._dot(vec, self.vectors[altre_extrem])
            if similitud > LLINDAR_ARESTA:
                arestes.append((max(0.0, 1.0 - similitud), altre_extrem))
        self._guardar_arestes(clau, arestes)
        tocats.append((clau, None))
        # als veins l'afegeixo al final (fora d'ordre): no cal empenyer mai
        # un extrem, perque ja es tancat al seu costat de la cerca i el
        # Dijkstra el troba amb la interseccio
        for pes, vei in arestes:
            if vei in self.posicio_node:
                self._completar_node(vei)
            self.dic_graf[vei][clau] = pes
            tocats.append((vei, clau))

    def _desfer_extrems(self, tocats):
        for node, extrem in reversed(tocats):
            if extrem is None:
                del self.dic_graf[node]
            else:
                del self.dic_graf[node][extrem]

    def _dijkstra(self, inici, final):
        # cami de pes minim entre inici i final (llista de claus o None)
        tocats = []
        try:
            for extrem, altre in ((inici, final), (final, inici)):
                if extrem not in self.posicio_node:
                    self._afegir_extrem(extrem, altre, tocats)
            return self._dijkstra_bidireccional(inici, final)
        finally:
            self._desfer_extrems(tocats)

    def _dijkstra_bidireccional(self, inici, final):
        # Dijkstra des dels dos extrems alhora (el graf no te direccio).
        #  - cota inicial: el millor cami directe o de 2 salts
        #  - nomes s'empenyen les arestes que encara poden millorar el millor
        #    cami: son les primeres del diccionari ordenat, paro amb un break
        #  - les trobades amb l'altre costat es busquen amb una interseccio
        #    de conjunts (es fa en C, molt mes rapid que recorrer les arestes)
        #  - s'atura quan cap cami nou pot millorar el millor trobat
        dic_graf = self.dic_graf
        completar = None if self.graf_complet else self._completar_node
        if completar is not None:
            for extrem in (inici, final):
                if extrem in self.posicio_node:
                    completar(extrem)
        heappop = heapq.heappop
        heappush = heapq.heappush
        infinit = float("inf")

        dist_inici = {inici: 0.0}
        dist_final = {final: 0.0}
        anterior_inici = {inici: None}
        anterior_final = {final: None}
        tancats_inici = set()
        tancats_final = set()
        millor_cost = infinit
        node_trobada = None

        # cota inicial: cami directe o de 2 salts (veins comuns)
        veins_a = dic_graf[inici]
        veins_b = dic_graf[final]
        if final in veins_a:
            millor_cost = veins_a[final]
            node_trobada = final
            dist_inici[final] = millor_cost
            anterior_inici[final] = inici
        for mig in (veins_a.keys() & veins_b.keys()):
            cost = veins_a[mig] + veins_b[mig]
            if cost < millor_cost:
                millor_cost = cost
                node_trobada = mig
        if node_trobada is not None and node_trobada != final:
            dist_inici[node_trobada] = veins_a[node_trobada]
            anterior_inici[node_trobada] = inici
            dist_final[node_trobada] = veins_b[node_trobada]
            anterior_final[node_trobada] = final

        cua_inici = [(0.0, inici)]
        cua_final = [(0.0, final)]
        while cua_inici and cua_final:
            top_inici = cua_inici[0][0]
            top_final = cua_final[0][0]
            if top_inici + top_final >= millor_cost:
                break
            # avanço pel costat amb la cua mes petita: si un extrem es en una
            # zona densa i l'altre en una zona buida, la cerca avança sobretot
            # per la buida (el criteri d'aturada es valid triant qualsevol costat)
            if len(cua_inici) <= len(cua_final):
                cua, dist, anterior, tancats = cua_inici, dist_inici, anterior_inici, tancats_inici
                dist_altre, tancats_altre, top_altre = dist_final, tancats_final, top_final
            else:
                cua, dist, anterior, tancats = cua_final, dist_final, anterior_final, tancats_final
                dist_altre, tancats_altre, top_altre = dist_inici, tancats_inici, top_inici
            distancia, node = heappop(cua)
            if node in tancats:
                continue
            tancats.add(node)
            if completar is not None and node in self.posicio_node:
                completar(node)
            arestes = dic_graf[node]
            # trobades amb els nodes ja tancats de l'altre costat
            for vei in (arestes.keys() & tancats_altre):
                cost = distancia + arestes[vei] + dist_altre[vei]
                if cost < millor_cost:
                    millor_cost = cost
                    node_trobada = vei
                    nova = distancia + arestes[vei]
                    if nova < dist.get(vei, infinit):
                        dist[vei] = nova
                        anterior[vei] = node
            # arestes prou curtes per poder millorar el millor cami
            limit = millor_cost - distancia - top_altre
            if limit <= 0:
                continue
            for vei, pes in arestes.items():
                if pes >= limit:
                    break
                if vei in tancats_altre:
                    continue
                nova = distancia + pes
                if nova < dist.get(vei, infinit):
                    dist[vei] = nova
                    anterior[vei] = node
                    heappush(cua, (nova, vei))

        if node_trobada is None:
            return None
        # tros des de l'inici fins al punt de trobada
        cami = []
        node = node_trobada
        while node is not None:
            cami.append(node)
            node = anterior_inici[node]
        cami.reverse()
        # tros des del punt de trobada fins al final
        node = anterior_final[node_trobada]
        while node is not None:
            cami.append(node)
            node = anterior_final[node]
        return cami

    def _cami_pel_punt_mig(self, inici, final):
        # alternativa si el graf no connecta els extrems: la imatge amb
        # prompt mes propera al punt mig entre les dues
        mig = self._normalitzar(list(map(add, self.vectors[inici], self.vectors[final])))
        millor = None
        millor_similitud = -2.0
        for clau, vec in self.nodes_amb_prompt:
            if clau == inici or clau == final:
                continue
            similitud = self._dot(mig, vec)
            if similitud > millor_similitud:
                millor_similitud = similitud
                millor = clau
        cami = [inici]
        if millor is not None:
            cami.append(millor)
        cami.append(final)
        return cami

    def find_similar_images(self, query_uuid: str, k: int = 10) -> Gallery:
        """
        Find k most similar images to a query image.

        PHASE 2: This is the main evaluation method for Phase 2.

        Args:
            query_uuid: UUID of the query image
            k: Number of similar images to return (default 10)

        Returns:
            Gallery object with images field containing top-k similar UUIDs
            ordered from most to least similar

        Example:
            system = RecommenderSystem("vectors.json")
            system.preprocess()
            gallery = system.find_similar_images("uuid_123", k=10)
            print(gallery.images)  # ['uuid_45', 'uuid_67', ..., 'uuid_99']

        Evaluation:
        - Metric: Recall@100 (your top-10 vs ground truth top-100)
        - Timing: Tested on 1,000 queries
        - Scoring: 25 pts for precision + 15 pts for speed


        TODO: Implement this method
        """
        # TODO:
        # 1. Get query vector from self.vectors
        # 2. Calculate similarity to other images (use cosine_similarity)
        # 3. Sort by similarity (descending)
        # 4. Create and return Gallery with top-k images

        gallery = Gallery()
        gallery.images = []
        if query_uuid in self.vectors:
            precalculats = self.veins_precalculats.get(query_uuid)
            if precalculats is not None and k <= len(precalculats):
                gallery.images = precalculats[:k]
            else:
                candidats = self._candidats(query_uuid, GRUPS_A_MIRAR)
                gallery.images = [vei for similitud, vei in heapq.nlargest(k, candidats)]
        return gallery

    def find_transition_prompts(self, uuid_1: str, uuid_2: str) -> list:
        """
        Find a transition path of prompts connecting two images.

        PHASE 3: This is the main evaluation method for Phase 3.

        Args:
            uuid_1: Starting image UUID
            uuid_2: Destination image UUID

        Returns:
            List of prompts describing the visual transition from uuid_1 to uuid_2
            First element should be prompt of uuid_1, last should be prompt of uuid_2
            Length of list represents number of transition steps

        Example:
            prompts = system.find_transition_prompts(uuid_start, uuid_end)
            # Returns: [
            #   "a cat in the snow",          # uuid_start
            #   "an animal in the snow",      # intermediate
            #   "a creature in the snow",     # intermediate
            #   "a dragon in the snow",       # intermediate
            #   "a dragon by a mountain",     # uuid_end
            # ]

        Evaluation:
        - Metric: Word overlap (how many words match ground truth)
        - Timing: Tested on 3 transitions
        - Scoring: 30 pts for quality + 10 pts for speed

        Algorithm overview:
        1. Get prompts for both images (use image_data if available)
        2. Extract meaningful words from prompts (stop word removal)
        3. Build a graph where nodes are images and edges connect similar images
        4. Return prompts along a path

        Key considerations:
        - Path quality: Should gradually transition from uuid_1 to uuid_2
        - Path length: Shorter paths are faster but may skip important intermediates

        TODO: Implement this method
        """
        # TODO:
        # 1. Validate that both UUIDs exist
        # 2. Get prompts using self.image_data if available
        # 3. Build set of images to explore
        # 4. Build similarity graph between candidates
        # 5. Find path 
        # 6. Extract and return prompts from path

        if uuid_1 in self.vectors and uuid_2 in self.vectors:
            if uuid_1 == uuid_2:
                cami = [uuid_1]
            else:
                cami = self._dijkstra(uuid_1, uuid_2)
                if cami is None:
                    cami = self._cami_pel_punt_mig(uuid_1, uuid_2)
            return [self.prompts.get(clau, "") for clau in cami]

        return []

