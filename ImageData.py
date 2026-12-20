# -*- coding: utf-8 -*-
"""
ImageData.py : metadades de les imatges (Func3)
"""

import os
import cfg

CAMPS = ["Prompt", "Model", "Seed", "CFG_Scale", "Steps",
         "Sampler", "Generated", "Created_Date"]

# mida dels trossos de text de l'index de prompts (trigrames)
MIDA_TROS = 3
# fragments de paraula indexats: de MIDA_TROS a MIDA_MAXIMA_FRAGMENT lletres
MIDA_MAXIMA_FRAGMENT = 16
# seguretat de memoria: si l'index de fragments supera aquestes claus,
# s'esborra sencer i les cerques fan servir nomes els trigrames
MAXIM_FRAGMENTS = 700000


class ImageData:

    def __init__(self):
        # diccionari uuid -> diccionari amb el path i les metadades
        self.imatges = {}
        # index per a les cerques de prompt (es manté a mesura que es
        # carreguen les metadades, aixi SearchMetadata no l'ha de construir):
        #   text_prompts: uuid -> prompt
        #   index_trossos: tros de 3 lletres -> conjunt d'uuids que el contenen
        #   index_fragments: fragment (3 lletres o mes) d'una paraula del
        #   prompt -> conjunt d'uuids. Una cerca sense espais sempre cau dins
        #   d'una sola paraula, aixi que la resposta es directament el conjunt
        self.text_prompts = {}
        self.index_trossos = {}
        self.index_fragments = {}
        self.fragments_actius = True
        self.mida_maxima_fragment = MIDA_MAXIMA_FRAGMENT

    def add_image(self, uuid: str, file: str):
        # si l'arxiu no existeix no l'afegeixo
        if uuid is None or file is None:
            return
        if not os.path.isfile(self._path_real(file)):
            return
        # si ja hi era, trec el prompt antic de l'index
        self._treure_de_l_index(uuid)
        # només guardo el path, les metadades queden buides (None)
        dades = {"file": file, "width": None, "height": None}
        for camp in CAMPS:
            dades[camp] = None
        self.imatges[uuid] = dades

    def remove_image(self, uuid: str):
        if uuid in self.imatges:
            self._treure_de_l_index(uuid)
            del self.imatges[uuid]

    def _treure_de_l_index(self, uuid: str):
        text = self.text_prompts.pop(uuid, None)
        if text is None:
            return
        parelles = [(self.index_trossos, self._trossos(text))]
        if self.fragments_actius:
            parelles.append((self.index_fragments, self._fragments(text)))
        for index, claus in parelles:
            for clau in claus:
                conjunt = index.get(clau)
                if conjunt is not None:
                    conjunt.discard(uuid)
                    if not conjunt:
                        del index[clau]

    def _afegir_a_l_index(self, uuid: str, text: str):
        self.text_prompts[uuid] = text
        parelles = [(self.index_trossos, self._trossos(text))]
        if self.fragments_actius:
            parelles.append((self.index_fragments, self._fragments(text)))
        for index, claus in parelles:
            for clau in claus:
                conjunt = index.get(clau)
                if conjunt is None:
                    index[clau] = {uuid}
                else:
                    conjunt.add(uuid)
        if self.fragments_actius and len(self.index_fragments) > MAXIM_FRAGMENTS:
            # massa gran: el desactivo sencer (mai queda a mitges)
            self.fragments_actius = False
            self.index_fragments = {}

    @staticmethod
    def _fragments(text: str) -> set:
        # tots els fragments diferents de MIDA_TROS lletres o mes de cada
        # paraula del text (paraula = tros entre espais)
        fragments = set()
        for paraula in set(text.split()):
            llargada = len(paraula)
            for inici in range(llargada - MIDA_TROS + 1):
                darrer = min(llargada, inici + MIDA_MAXIMA_FRAGMENT)
                for final in range(inici + MIDA_TROS, darrer + 1):
                    fragments.add(paraula[inici:final])
        return fragments

    @staticmethod
    def _trossos(text: str) -> set:
        # tots els trossos diferents de MIDA_TROS lletres del text
        return {text[posicio:posicio + MIDA_TROS]
                for posicio in range(len(text) - MIDA_TROS + 1)}

    def _path_real(self, file: str) -> str:
        if os.path.isfile(file):
            return file
        path = os.path.join(cfg.ROOT_DIR, file)
        if os.path.isfile(path):
            return path
        # per si ve amb "../" davant
        net = file
        while net.startswith("../"):
            net = net[3:]
        return os.path.join(cfg.ROOT_DIR, net)

    def load_metadata(self, uuid: str):
        if uuid not in self.imatges:
            return

        dades = self.imatges[uuid]
        path = self._path_real(dades["file"])

        if not os.path.isfile(path):
            return
        meta = cfg.read_png_metadata(path)
        if meta is None:
            meta = {}

        # si un camp no hi és, queda None
        for camp in CAMPS:
            valor = meta.get(camp)
            dades[camp] = str(valor) if valor is not None else None

        # actualitzo l'index de prompts
        self._treure_de_l_index(uuid)
        if dades["Prompt"] is not None:
            self._afegir_a_l_index(uuid, dades["Prompt"])

        dades["width"], dades["height"] = self._llegir_dimensions(path)

    def _llegir_dimensions(self, path: str):
        # les dimensions estan al chunk IHDR
        try:
            with open(path, "rb") as f:
                cap = f.read(24)
            amplada = int.from_bytes(cap[16:20], "big")
            alcada = int.from_bytes(cap[20:24], "big")
            return amplada, alcada
        except Exception:
            return None, None

    def _get(self, uuid: str, camp: str) -> str:
        # si la imatge no existeix retorno None
        if uuid not in self.imatges:
            return None
        return self.imatges[uuid][camp]

    def get_prompt(self, uuid: str) -> str:
        return self._get(uuid, "Prompt")

    def get_model(self, uuid: str) -> str:
        return self._get(uuid, "Model")

    def get_seed(self, uuid: str) -> str:
        return self._get(uuid, "Seed")

    def get_cfg_scale(self, uuid: str) -> str:
        return self._get(uuid, "CFG_Scale")

    def get_steps(self, uuid: str) -> str:
        return self._get(uuid, "Steps")

    def get_sampler(self, uuid: str) -> str:
        return self._get(uuid, "Sampler")

    def get_generated(self, uuid: str) -> str:
        return self._get(uuid, "Generated")

    def get_created_date(self, uuid: str) -> str:
        return self._get(uuid, "Created_Date")

    def get_filename(self, uuid: str) -> str:
        if uuid not in self.imatges:
            return None
        return self.imatges[uuid]["file"]

    def get_dimensions(self, uuid: str) -> tuple:
        if uuid not in self.imatges:
            return None
        dades = self.imatges[uuid]
        if dades["width"] is None:
            return None
        return (dades["width"], dades["height"])

    def get_uuids(self) -> list:
        return list(self.imatges.keys())

    def __len__(self):
        return len(self.imatges)

    def __str__(self):
        return f"ImageData: {len(self.imatges)} imatges"
