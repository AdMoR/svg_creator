"""Semantic category of a natural SVG, zero-shot: the concept (ColorSVG category, or the cleaned RULER item-1 title) and the instruction are
embedded with the local sentence model all-MiniLM-L6-v2 and compared with ~20 exemplar words per category.

category score = mean of the 3 best exemplar similarities; sample score = 0.8 x concept + 0.2 x instruction. A sample whose best score is below
MIN_SCORE, or within MIN_MARGIN of the second category, keeps its best category with `semantic_confident = False`.
"""
from __future__ import annotations

import re

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SCORE, MIN_MARGIN = .45, .03
CATEGORIES = {
    "person": "person man woman child baby face head people character doctor worker student hand eye body girl boy family smiling face",
    "animal": "animal dog cat bird fish horse cow pig rabbit bear lion elephant insect butterfly bee frog duck penguin owl snake monkey",
    "plant": "plant tree flower leaf cactus rose tulip palm tree grass bush sunflower clover forest seedling potted plant branch",
    "food_drink": "food fruit apple banana vegetable carrot tomato cake pizza sandwich bread coffee tea drink bottle wine ice cream candy cookie soup",
    "building": "building house home tower castle church bridge skyscraper barn shop school hospital factory temple tent lighthouse city",
    "vehicle": "vehicle car bus truck bicycle motorcycle train airplane helicopter boat ship rocket tractor taxi ambulance scooter",
    "device": "phone smartphone computer laptop monitor television camera battery headphones speaker printer keyboard robot watch microphone router",
    "tool_object": "tool hammer wrench scissors key lamp chair table sofa bed bag book pencil pen mug cup bucket broom box umbrella clock candle",
    "clothing": "clothing shirt dress pants hat cap shoe boot sock glove scarf jacket glasses tie sandal handbag ring necklace",
    "sport_game": "sport ball football basketball tennis racket golf trophy medal chess dice playing card toy game controller skateboard bowling",
    "sign_symbol": "sign symbol arrow logo letter number check mark cross plus heart symbol warning sign button chart graph gear settings menu badge flag",
    "nature_weather": "sun moon star cloud rain snow snowflake lightning fire flame mountain wave water drop rainbow wind volcano earth planet",
    "shape_pattern": "circle square triangle line dot spiral pattern geometric shape abstract polygon hexagon frame border stripes",
    "scene": "scene landscape beach street park room interior city skyline night sky garden view picnic camping desk setup",
}
JUNK = re.compile(r"\b(identity|icon|overall|concept|readability|recognition|recognizability|identification|recognizable|illustration|"
                  r"symbol|depiction|silhouette|and|as|an?|the|with|of)\b", re.I)


def clean(concept: str) -> str:
    c = re.sub(r"[\(\[].*?[\)\]]|[—–:/,]", " ", concept); c = JUNK.sub(" ", c); c = re.sub(r"\s+", " ", c).strip()
    return c or concept


def _words(v: str) -> list[str]:
    """Exemplars: two-word entries kept together (palm tree, ice cream, ...)."""
    two = {"palm tree", "potted plant", "ice cream", "check mark", "heart symbol", "warning sign", "game controller", "playing card", "smiling face", "night sky", "desk setup"}
    w = v.split(); out = []; i = 0
    while i < len(w):
        if i + 1 < len(w) and f"{w[i]} {w[i + 1]}" in two: out.append(f"{w[i]} {w[i + 1]}"); i += 2
        else: out.append(w[i]); i += 1
    return out


class SemanticTagger:
    def __init__(self, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MODEL, device=device); self.names = list(CATEGORIES)
        self.ex = [self.model.encode(_words(v), normalize_embeddings=True) for v in CATEGORIES.values()]

    def _scores(self, emb):
        out = np.zeros((len(emb), len(self.ex)))
        for j, E in enumerate(self.ex): out[:, j] = np.sort(emb @ E.T, 1)[:, -3:].mean(1)
        return out

    def tag(self, concepts: list[str], instructions: list[str], batch: int = 512) -> list[dict]:
        a = self.model.encode([clean(c) for c in concepts], batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
        b = self.model.encode(instructions, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)
        sim = .8 * self._scores(a) + .2 * self._scores(b); order = np.argsort(-sim, 1); out = []
        for i in range(len(concepts)):
            j, k = order[i, 0], order[i, 1]; s1, s2 = float(sim[i, j]), float(sim[i, k])
            out.append({"semantic": self.names[j], "semantic_second": self.names[k], "semantic_score": round(s1, 3),
                        "semantic_confident": bool(s1 >= MIN_SCORE and s1 - s2 >= MIN_MARGIN)})
        return out
