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
import time
import random
import heapq
from operator import mul, add

# Fase 2: index per grups (k-means)
NUM_GRUPS = 100
ITERACIONS_KMEANS = 4
GRUPS_A_MIRAR = 3          # grups mes propers on busquem candidats
VEINS_PRECALCULATS = 10    # veins que es guarden per cada imatge

# Fase 3: dues imatges estan connectades si la seva similitud arriba al
# llindar. El pes de l'aresta es 1 - similitud i el cami es el de pes minim.
LLINDAR_ARESTA = 0.70
# temps maxim per transicio: els primers passos ja troben el millor cami
# directe o de 2 salts; la resta nomes comprova que no n'hi ha cap de millor
TEMPS_MAXIM_TRANSICIO = 3.0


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
        self.veins_graf = {}             # Fase 3: memoria de veins calculats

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

        # 4: Fase 3, nodes del graf (imatges amb prompt i vector)
        self.nodes_amb_prompt = [(clau, self.vectors[clau])
                                 for clau in self.prompts if clau in self.vectors]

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
        return sum(map(mul, vec_a, vec_b))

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
                vec = self.vectors[clau]
                similituds = [self._dot(vec, centre) for centre in self.centres]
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
            similituds = [self._dot(vec, centre) for centre in self.centres]
        millors_grups = heapq.nlargest(grups_a_mirar, range(len(similituds)),
                                       key=similituds.__getitem__)
        candidats = []
        for grup in millors_grups:
            for altra in self.grups[grup]:
                if altra != clau:
                    candidats.append((self._dot(vec, self.vectors[altra]), altra))
        return candidats

    def _veins_del_graf(self, clau):
        # arestes (pes, vei) cap a les imatges amb prompt prou semblants.
        # Es calculen nomes quan cal i es guarden per a les seguents consultes
        arestes = self.veins_graf.get(clau)
        if arestes is None:
            vec = self.vectors[clau]
            arestes = []
            for altra, vec_altra in self.nodes_amb_prompt:
                similitud = sum(map(mul, vec, vec_altra))
                if similitud >= LLINDAR_ARESTA and altra != clau:
                    arestes.append((1.0 - similitud, altra))
            self.veins_graf[clau] = arestes
        return arestes

    def _arestes(self, clau, extrems):
        # veins del graf + els extrems de la consulta (poden no tenir prompt)
        arestes = list(self._veins_del_graf(clau))
        for extrem in extrems:
            if extrem != clau and extrem not in self.prompts:
                similitud = self._dot(self.vectors[clau], self.vectors[extrem])
                if similitud >= LLINDAR_ARESTA:
                    arestes.append((1.0 - similitud, extrem))
        return arestes

    def _dijkstra_bidireccional(self, inici, final):
        # Dijkstra des dels dos extrems alhora; s'atura quan cap cami
        # nou pot millorar el millor trobat. Retorna la llista de claus.
        extrems = (inici, final)
        distancies = ({inici: 0.0}, {final: 0.0})
        anteriors = ({inici: None}, {final: None})
        cues = ([(0.0, inici)], [(0.0, final)])
        tancats = (set(), set())
        millor_cost = float("inf")
        node_trobada = None
        temps_limit = time.perf_counter() + TEMPS_MAXIM_TRANSICIO

        while cues[0] and cues[1]:
            if cues[0][0][0] + cues[1][0][0] >= millor_cost:
                break
            if node_trobada is not None and time.perf_counter() > temps_limit:
                break
            # avanço pel costat amb la distancia mes petita
            costat = 0 if cues[0][0][0] <= cues[1][0][0] else 1
            altre = 1 - costat
            distancia, node = heapq.heappop(cues[costat])
            if node in tancats[costat]:
                continue
            tancats[costat].add(node)
            for pes, vei in self._arestes(node, extrems):
                nova = distancia + pes
                if nova < distancies[costat].get(vei, float("inf")):
                    distancies[costat][vei] = nova
                    anteriors[costat][vei] = node
                    heapq.heappush(cues[costat], (nova, vei))
                    if vei in distancies[altre]:
                        total = nova + distancies[altre][vei]
                        if total < millor_cost:
                            millor_cost = total
                            node_trobada = vei

        if node_trobada is None:
            return None
        cami = []
        node = node_trobada
        while node is not None:
            cami.append(node)
            node = anteriors[0][node]
        cami.reverse()
        node = anteriors[1][node_trobada]
        while node is not None:
            cami.append(node)
            node = anteriors[1][node]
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
                cami = self._dijkstra_bidireccional(uuid_1, uuid_2)
                if cami is None:
                    cami = self._cami_pel_punt_mig(uuid_1, uuid_2)
            return [self.prompts.get(clau, "") for clau in cami]

        return []

