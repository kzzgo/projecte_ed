# -*- coding: utf-8 -*-
"""
SearchMetadata.py : cerques per metadades (Func6)
"""


from bisect import bisect_right

# separador entre prompts dins el text unit (no pot apareixer en un prompt)
SEPARADOR = "\x00"


class SearchMetadata:

    def __init__(self, image_data):
        self.data = image_data
        # llista (uuid, prompt) per no cridar get_prompt a cada cerca
        self.prompts = []
        self._crear_index()

    def _crear_index(self):
        self.prompts = []
        for uuid in self.data.get_uuids():
            text = self.data.get_prompt(uuid)
            if text is not None:
                self.prompts.append((uuid, str(text)))
        self.mida = len(self.data)

        # tots els prompts units en un sol text, amb la posicio on comenca
        # cadascun: aixi una cerca es un str.find sobre un unic string
        self.uuids_ordenats = [uuid for uuid, text in self.prompts]
        self.inicis = []
        posicio = 0
        for uuid, text in self.prompts:
            self.inicis.append(posicio)
            posicio += len(text) + 1
        self.text_unit = SEPARADOR.join(text for uuid, text in self.prompts)
        # el separador dins un prompt trencaria la cerca: en aquest cas
        # faig servir la cerca simple
        self.cerca_rapida = all(SEPARADOR not in text for uuid, text in self.prompts)

    def _cerca(self, getter, sub: str) -> list:
        resultat = []
        if sub is None:
            return resultat
        sub = str(sub)
        for uuid in self.data.get_uuids():
            valor = getter(uuid)
            if valor is not None and str(valor).find(sub) != -1:
                resultat.append(uuid)
        return resultat

    def prompt(self, sub: str) -> list:
        if sub is None:
            return []
        sub = str(sub)
        # si han canviat les imatges torno a fer la llista
        if self.mida != len(self.data):
            self._crear_index()
        if not self.cerca_rapida or SEPARADOR in sub or sub == "":
            return [uuid for uuid, text in self.prompts if sub in text]

        resultat = []
        text_unit = self.text_unit
        inicis = self.inicis
        total_prompts = len(inicis)
        posicio = text_unit.find(sub)
        while posicio != -1:
            # prompt on ha aparegut la subcadena
            index_prompt = bisect_right(inicis, posicio) - 1
            resultat.append(self.uuids_ordenats[index_prompt])
            # salto al prompt seguent (cada uuid nomes un cop)
            if index_prompt + 1 >= total_prompts:
                break
            posicio = text_unit.find(sub, inicis[index_prompt + 1])
        return resultat

    def model(self, sub: str) -> list:
        return self._cerca(self.data.get_model, sub)

    def seed(self, sub: str) -> list:
        return self._cerca(self.data.get_seed, sub)

    def cfg_scale(self, sub: str) -> list:
        return self._cerca(self.data.get_cfg_scale, sub)

    def steps(self, sub: str) -> list:
        return self._cerca(self.data.get_steps, sub)

    def sampler(self, sub: str) -> list:
        return self._cerca(self.data.get_sampler, sub)

    def date(self, sub: str) -> list:
        return self._cerca(self.data.get_created_date, sub)

    def generated(self, sub: str) -> list:
        return self._cerca(self.data.get_generated, sub)

    def dimensions(self, width: int, height: int) -> list:
        resultat = []
        try:
            buscat = (int(width), int(height))
        except (TypeError, ValueError):
            return resultat
        for uuid in self.data.get_uuids():
            if self.data.get_dimensions(uuid) == buscat:
                resultat.append(uuid)
        return resultat

    def and_operator(self, list1: list, list2: list) -> list:
        # els que son a les dues llistes
        list1 = list1 or []
        segona = set(list2 or [])
        resultat = []
        for uuid in list1:
            if uuid in segona and uuid not in resultat:
                resultat.append(uuid)
        return resultat

    def or_operator(self, list1: list, list2: list) -> list:
        # els d'alguna de les dues, sense repetir
        resultat = []
        for uuid in (list1 or []) + (list2 or []):
            if uuid not in resultat:
                resultat.append(uuid)
        return resultat

    def __str__(self):
        return f"SearchMetadata ({len(self.data)} imatges)"
