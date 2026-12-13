"""Concept linking: decide which standard medical concept a sentence is about.

"Anaemia.", "Anemia", "low haemoglobin" and "Hb low" must all land on one concept name, or two letters can
never be compared. This module has the concept list and two ways to link a mention to it:

1. dictionary: the longest known name or synonym found in the sentence (the baseline).
2. MedEmbed: the concept whose names are closest in meaning (cosine similarity), or none if even the best is too far.
A third, "hybrid", asks the dictionary first and MedEmbed only when the dictionary finds nothing.

The concept list was written from the concept names the generator uses, so the letters are easy for the
dictionary. The hard linking set (datasets/hard_links.csv) is the fair test.
"""
import re

# canonical name: (kind, [other names]). The canonical name is also a name.
CONCEPTS: dict[str, tuple[str, list[str]]] = {
    # conditions
    "anemia": ("condition", ["anaemia", "low haemoglobin", "low hemoglobin", "low blood count", "anaemic", "anemic"]),
    "essential hypertension": ("condition", ["hypertension", "high blood pressure", "htn", "raised blood pressure"]),
    "diabetes mellitus type 2": ("condition", ["type 2 diabetes", "t2dm", "type 2 diabetes mellitus", "dm2", "type ii diabetes"]),
    "hyperlipidemia": ("condition", ["hyperlipidaemia", "high cholesterol", "raised cholesterol", "elevated cholesterol", "dyslipidemia"]),
    "ischemic heart disease": ("condition", ["ischaemic heart disease", "coronary heart disease", "coronary artery disease", "cad", "ihd"]),
    "heart attack": ("condition", ["myocardial infarction", "mi", "stemi", "nstemi",
                                   "acute st segment elevation myocardial infarction",
                                   "acute non-st segment elevation myocardial infarction"]),
    "stroke": ("condition", ["cva", "cerebrovascular accident"]),
    "breast cancer": ("condition", ["malignant neoplasm of breast"]),
    "colon cancer": ("condition", ["malignant neoplasm of colon", "bowel cancer", "colorectal cancer"]),
    "acid reflux": ("condition", ["gerd", "heartburn", "gastro-oesophageal reflux", "reflux"]),
    "asthma": ("condition", []),
    "atrial fibrillation": ("condition", ["af", "afib"]),
    "carpal tunnel syndrome": ("condition", ["wrist nerve compression"]),
    "chronic intractable migraine without aura": ("condition", ["chronic migraine without aura"]),
    "chronic kidney disease stage 1": ("condition", ["ckd stage 1"]),
    "chronic kidney disease stage 2": ("condition", ["ckd stage 2"]),
    "chronic obstructive bronchitis": ("condition", ["chronic bronchitis"]),
    "chronic sinusitis": ("condition", ["long-term sinus inflammation"]),
    "disorder of kidney due to diabetes mellitus": ("condition", ["diabetic kidney disease", "diabetic nephropathy", "kidney damage from diabetes"]),
    "early cataract": ("condition", []),
    "fibromyalgia": ("condition", []),
    "gout": ("condition", []),
    "hyperglycemia": ("condition", ["hyperglycaemia", "high blood sugar", "raised blood sugar", "raised blood glucose"]),
    "hypertriglyceridemia": ("condition", ["hypertriglyceridaemia", "high triglycerides"]),
    "hypothyroidism": ("condition", ["underactive thyroid"]),
    "metabolic syndrome x": ("condition", ["metabolic syndrome"]),
    "microalbuminuria due to type 2 diabetes mellitus": ("condition", []),
    "neuropathy due to type 2 diabetes mellitus": ("condition", ["diabetic neuropathy"]),
    "osteoarthritis of knee": ("condition", ["knee arthritis", "knee osteoarthritis"]),
    "osteoporosis": ("condition", ["thinning of the bones", "brittle bones"]),
    "polyp of colon": ("condition", ["colon polyp", "colonic polyp"]),
    "rheumatoid arthritis": ("condition", ["ra"]),
    "seizure disorder": ("condition", ["epilepsy", "seizures"]),
    "sleep apnea": ("condition", ["sleep apnoea", "osa", "pauses in breathing during sleep"]),
    "tuberculosis": ("condition", ["tb"]),
    # symptoms
    "ankle swelling": ("symptom", ["swollen ankles", "ankle oedema", "ankle edema"]),
    "chest pain": ("symptom", ["cp", "pain in the chest"]),
    "dizziness": ("symptom", ["dizzy", "light-headedness"]),
    "headache": ("symptom", []),
    "nausea": ("symptom", ["feeling sick"]),
    "night sweats": ("symptom", []),
    "palpitations": ("symptom", []),
    "shortness of breath": ("symptom", ["sob", "breathlessness", "dyspnoea", "dyspnea"]),
    # lab tests
    "bmi": ("lab", ["body mass index"]),
    "hba1c": ("lab", ["hb a1c", "glycated haemoglobin", "glycated hemoglobin"]),
    "ldl cholesterol": ("lab", ["ldl", "bad cholesterol"]),
    "diastolic blood pressure": ("lab", ["diastolic bp"]),
    "systolic blood pressure": ("lab", ["systolic bp"]),
    # medicines
    "acetaminophen": ("medicine", ["paracetamol", "tylenol"]),
    "albuterol": ("medicine", ["salbutamol", "ventolin"]),
    "alendronic acid": ("medicine", ["alendronate", "fosamax"]),
    "amlodipine": ("medicine", []),
    "aspirin": ("medicine", []),
    "atenolol": ("medicine", []),
    "budesonide": ("medicine", []),
    "clopidogrel": ("medicine", []),
    "digoxin": ("medicine", []),
    "doxycycline": ("medicine", []),
    "ferrous sulfate": ("medicine", ["ferrous sulphate", "iron tablets"]),
    "fluticasone": ("medicine", []),
    "hydrochlorothiazide": ("medicine", ["hctz"]),
    "ibuprofen": ("medicine", ["advil", "nurofen"]),
    "insulin": ("medicine", []),
    "lisinopril": ("medicine", []),
    "loratadine": ("medicine", []),
    "lovastatin": ("medicine", []),
    "metformin": ("medicine", ["glucophage"]),
    "metoprolol": ("medicine", []),
    "naproxen": ("medicine", []),
    "nitroglycerin": ("medicine", ["glyceryl trinitrate", "gtn"]),
    "prasugrel": ("medicine", []),
    "ramipril": ("medicine", []),
    "rosuvastatin": ("medicine", []),
    "simvastatin": ("medicine", ["zocor"]),
    "verapamil": ("medicine", []),
    "warfarin": ("medicine", []),
    # allergies that are not also a medicine in the list
    "codeine": ("medicine", []),
    "penicillin": ("medicine", []),
    "sulfonamide antibiotics": ("medicine", ["sulphonamide antibiotics", "sulfa drugs"]),
    "drug allergy": ("allergy", ["nkda", "drug allergies", "no known drug allergies", "no known allergies"]),
}

# Some word spellings differ between UK and US English. One pass makes both spellings the same.
_SPELLING = [("haem", "hem"), ("aem", "em"), ("oed", "ed"), ("oea", "ea"), ("sulph", "sulf")]


def normalise(text: str) -> str:
    """Lowercase, one spelling, punctuation to spaces (keeping decimals and the minus inside 'non-st')."""
    text = text.lower()
    for old, new in _SPELLING:
        text = text.replace(old, new)
    text = re.sub(r"[^a-z0-9.\- ]", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .-")


def _normalise_mapped(text: str) -> tuple[str, list[int]]:
    """Like normalise, but every output character remembers where it came from in the original text.
    Spelling rules only delete or swap letters, so a match in the normalised text can be cut out of the original."""
    low = text.lower()
    out, origin, i = [], [], 0
    while i < len(low):
        if low.startswith("haem", i):
            out += ["h", "e", "m"]; origin += [i, i + 2, i + 3]; i += 4
        elif low.startswith("aem", i):
            out += ["e", "m"]; origin += [i + 1, i + 2]; i += 3
        elif low.startswith("oed", i) or low.startswith("oea", i):
            out += [low[i + 1], low[i + 2]]; origin += [i + 1, i + 2]; i += 3
        elif low.startswith("sulph", i):
            out += list("sulf"); origin += [i, i + 1, i + 2, i + 4]; i += 5
        else:
            out.append(low[i] if re.match(r"[a-z0-9.\- ]", low[i]) else " "); origin.append(i); i += 1
    return "".join(out), origin


def find_names(text: str) -> list[tuple[int, int, str]]:
    """Every known name in the text as (start, end, concept) in the ORIGINAL text, longest names first,
    never overlapping an already found one."""
    clean, origin = _normalise_mapped(text)
    taken: list[tuple[int, int]] = []
    found = []
    for pattern, concept in _PATTERNS:
        for match in pattern.finditer(clean):
            start, end = match.start(), match.end()
            if any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            found.append((origin[start], origin[end - 1] + 1, concept))
    return sorted(found)


def names_of(canonical: str) -> list[str]:
    return [canonical, *CONCEPTS[canonical][1]]


def all_names() -> list[tuple[str, str]]:
    """(name, concept) for every name and synonym, normalised, longest first."""
    pairs = {(normalise(name), concept) for concept in CONCEPTS for name in names_of(concept)}
    return sorted(pairs, key=lambda pair: (-len(pair[0]), pair[0]))


_NAMES = all_names()
_PATTERNS = [(re.compile(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])"), concept) for name, concept in _NAMES]


def link_dictionary(text: str) -> str | None:
    """The concept of the longest name found in the text, or None. Longest first means 'diabetic kidney disease'
    wins over 'kidney'."""
    clean = normalise(text)
    for pattern, concept in _PATTERNS:
        if pattern.search(clean):
            return concept
    return None


# Words around the condition that say something about status, person, dose or date, not about which condition it is.
_CUE = re.compile(r"\b(no history of|no known|no|not|never|denies|denied|without|negative for|possible|query|suspected|probable|"
                  r"likely|father|mother|brother|sister|parent|had|has|with|test)\b", re.IGNORECASE)
_TAIL = re.compile(r"(\d+(\.\d+)?\s*(mg|mcg|g|ml|units?)\b.*$|\(.*$|\|.*$)", re.IGNORECASE)


def mention_of(sentence: str) -> str:
    """The sentence without cue words, dose, brackets and the value columns of lab rows: what is left names the concept."""
    text = _TAIL.sub("", sentence)
    text = _CUE.sub(" ", text)
    text = re.sub(r"[^\w\s\-/.]", " ", text)
    return re.sub(r"\s+", " ", text).strip(" .")


class EmbeddingLinker:
    """Link by meaning: embed every name of every concept once, then pick the concept with the closest name."""

    def __init__(self, encode, threshold: float = 0.0):
        """`encode` turns a list of texts into a matrix of vectors (any sentence embedding model)."""
        import numpy as np
        self._np, self._encode, self.threshold = np, encode, threshold
        self._names = [(name, concept) for name, concept in _NAMES]
        self._vectors = self._unit(encode([name for name, _ in self._names]))

    def _unit(self, vectors):
        vectors = self._np.asarray(vectors, dtype=self._np.float32)
        return vectors / self._np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-9)

    def scores(self, mentions: list[str]) -> list[tuple[str, float]]:
        """For each mention, (best concept, its cosine similarity), with no threshold applied."""
        similarity = self._unit(self._encode(mentions)) @ self._vectors.T
        best = similarity.argmax(axis=1)
        return [(self._names[i][1], float(similarity[row, i])) for row, i in enumerate(best)]

    def link(self, mentions: list[str]) -> list[str | None]:
        return [concept if score >= self.threshold else None for concept, score in self.scores(mentions)]

    def top_concepts(self, mention: str, allowed=None, n: int = 3) -> list[tuple[str, float]]:
        """The n closest concepts to a mention (best name per concept), optionally only among `allowed` concepts.
        Used to say 'did you mean ...' when the best score is under the threshold."""
        similarity = self._unit(self._encode([mention])) @ self._vectors.T
        best: dict = {}
        for (name, concept), score in zip(self._names, similarity[0]):
            if allowed is None or concept in allowed:
                best[concept] = max(best.get(concept, -1.0), float(score))
        return sorted(best.items(), key=lambda kv: -kv[1])[:n]


# Everyday names for a group of drugs. The meaning model cannot know that 'blood thinner' is a drug class, so the group is
# written down. WRITTEN BY CLAUDE, NOT CHECKED BY A CLINICIAN: the medical grouping is flagged in the report.
# class name: (phrases people say, the drug concepts of that class)
DRUG_CLASSES: dict[str, tuple[list[str], list[str]]] = {
    "blood thinner": (["blood thinner", "blood thinners", "anticoagulant", "antiplatelet", "anti-clotting", "anticlotting"],
                      ["warfarin", "clopidogrel", "prasugrel", "aspirin"]),
    "painkiller": (["painkiller", "painkillers", "pain killer", "pain killers", "pain relief", "pain reliever", "analgesic"],
                   ["acetaminophen", "ibuprofen", "naproxen", "codeine", "aspirin"]),
    "anti-inflammatory": (["nsaid", "anti-inflammatory", "anti inflammatory"], ["ibuprofen", "naproxen", "aspirin"]),
    "water pill": (["water pill", "water tablet", "diuretic"], ["hydrochlorothiazide"]),
    "blood pressure medicine": (["blood pressure pill", "blood pressure tablet", "blood pressure medicine", "blood pressure medication",
                                 "blood pressure drug", "antihypertensive"],
                                ["lisinopril", "ramipril", "amlodipine", "atenolol", "metoprolol", "verapamil", "hydrochlorothiazide"]),
    "cholesterol medicine": (["statin", "cholesterol pill", "cholesterol tablet", "cholesterol medicine", "cholesterol medication",
                              "cholesterol drug"], ["simvastatin", "lovastatin", "rosuvastatin"]),
    "diabetes medicine": (["diabetes pill", "diabetes medicine", "diabetes medication", "diabetes drug", "sugar pill", "sugar medicine"],
                          ["metformin", "insulin"]),
    "inhaler": (["inhaler", "puffer"], ["albuterol", "budesonide", "fluticasone"]),
    "beta blocker": (["beta blocker", "beta-blocker"], ["atenolol", "metoprolol"]),
}
_CLASS_PATTERNS = sorted(((re.compile(r"(?<![a-z0-9])" + re.escape(normalise(phrase)) + r"s?(?![a-z0-9])"), name)
                          for name, (phrases, _) in DRUG_CLASSES.items() for phrase in phrases),
                         key=lambda item: -len(item[0].pattern))


def link_class(text: str) -> tuple[str, list[str]] | None:
    """(class name, its drug concepts) if the text uses an everyday drug-class phrase, else None. Longest phrase wins."""
    clean = normalise(text)
    for pattern, name in _CLASS_PATTERNS:
        if pattern.search(clean):
            return name, list(DRUG_CLASSES[name][1])
    return None


def gap_of(top: list[tuple[str, float]]) -> float:
    """How far the best topic is ahead of the second best (a near-tie means the model is not sure)."""
    return top[0][1] - top[1][1] if len(top) > 1 else 1.0


def link_hybrid(text: str, embedding_answer: str | None) -> str | None:
    """The dictionary first. Only when it finds nothing is the meaning-based answer used."""
    return link_dictionary(text) or embedding_answer
