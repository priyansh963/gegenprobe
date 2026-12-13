"""The three model readers of a pair answer (status model, pair model, NLI), loaded only when a pair first needs them."""
from gegenprobe import nli_model, pair_model, status_models


def make(status_path="data/models/status_bge_v2_s42", pairs_path="data/models/pairs_bge_s42", nli_context=True):
    """Returns (read, pair_reader, nli_reader) for Session. One load, shared by every topic.
    nli_context=False shows the NLI model the bare sentences (the old setting, kept for the ablation)."""
    models = {}

    def load():
        if not models:
            models["status"] = status_models.load_finetuned(status_path)
            models["pair"] = pair_model.load(pairs_path)
            models["nli"] = nli_model.load()

    def read_all(items):
        """(status, subject, time) for every sentence: what a new letter's claims need."""
        load()
        out = status_models.predict_finetuned(*models["status"], items)
        return list(zip(out["status"], out["subject"], out["time"]))

    def read(items):
        return [(status, subject) for status, subject, _ in read_all(items)]

    read.all = read_all

    def pair_reader(pairs):
        load()
        return pair_model.predict(*models["pair"], pairs)

    def nli_reader(pairs):
        load()
        net, tok, names = models["nli"]
        return nli_model.predict(net, tok, names, pairs, context=nli_context)

    return read, pair_reader, nli_reader
