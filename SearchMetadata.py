# -*- coding: utf-8 -*-
"""
SearchMetadata.py : cerques per metadades (Func6)
"""


class SearchMetadata:

    def __init__(self, image_data):
        self.data = image_data
        # si ImageData ja té l'index de prompts (es construeix mentre es
        # carreguen les imatges) el faig servir directament
        self.te_index = (hasattr(image_data, "index_trossos")
                         and hasattr(image_data, "index_fragments")
                         and hasattr(image_data, "mida_maxima_fragment")
                         and hasattr(image_data, "text_prompts"))
        # llista (uuid, prompt) per no cridar get_prompt a cada cerca
        self.prompts = []
        if not self.te_index:
            self._crear_index()

    def _crear_index(self):
        self.prompts = []
        for uuid in self.data.get_uuids():
            text = self.data.get_prompt(uuid)
            if text is not None:
                self.prompts.append((uuid, str(text)))
        self.mida = len(self.data)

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
        if self.te_index:
            return self._prompt_amb_index(sub)
        # si han canviat les imatges torno a fer la llista
        if self.mida != len(self.data):
            self._crear_index()
        return [uuid for uuid, text in self.prompts if sub in text]

    def _prompt_amb_index(self, sub: str) -> list:
        textos = self.data.text_prompts
        mida = len(sub)
        # subcadenes curtes: no hi ha trossos, miro tots els prompts
        if mida < 3:
            return [uuid for uuid, text in textos.items() if sub in text]

        # sense espais: la subcadena cau dins d'una paraula -> resposta directa
        if (self.data.fragments_actius and mida <= self.data.mida_maxima_fragment
                and sub.split() == [sub]):
            conjunt = self.data.index_fragments.get(sub)
            return list(conjunt) if conjunt else []

        index = self.data.index_trossos
        conjunts = []
        for posicio in range(mida - 2):
            conjunt = index.get(sub[posicio:posicio + 3])
            if not conjunt:
                return []          # algun tros no apareix enlloc
            conjunts.append(conjunt)
        # amb 3 lletres el conjunt ja es la resposta exacta
        if mida == 3:
            return list(conjunts[0])
        # candidats: els que tenen tots els trossos (començo pel conjunt
        # mes petit) i despres comprovo la subcadena sencera
        conjunts.sort(key=len)
        candidats = conjunts[0].intersection(*conjunts[1:])
        return [uuid for uuid in candidats if sub in textos[uuid]]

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
