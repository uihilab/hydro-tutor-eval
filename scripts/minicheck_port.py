import re

import torch
from nltk.tokenize import sent_tokenize
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "lytang/MiniCheck-Flan-T5-Large"
CHUNK_WORDS, MAX_LEN, BATCH = 400, 2048, 4


class MiniCheck:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(self.device).eval()
        ids = [self.tok(x, add_special_tokens=False).input_ids for x in ("0", "1")]
        self.labels = [i[0] for i in ids]

    @staticmethod
    def chunks(doc):
        words = doc.split()
        return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, max(len(words), 1), CHUNK_WORDS)]

    @torch.no_grad()
    def _pairs(self, pairs):
        order = sorted(range(len(pairs)), key=lambda j: -len(pairs[j][0]) - len(pairs[j][1]))
        pairs = [pairs[j] for j in order]
        out = []
        for i in range(0, len(pairs), BATCH):
            if i % (BATCH * 50) == 0 and self.device == "cuda":
                torch.cuda.empty_cache()
            if i % (BATCH * 250) == 0:
                print(f"  minicheck {i}/{len(pairs)}", flush=True)
            texts = [f"premise: {d} hypothesis: {c}" for d, c in pairs[i:i + BATCH]]
            enc = self.tok(texts, max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt").to(self.device)
            dec = torch.zeros((enc.input_ids.size(0), 1), dtype=torch.long, device=self.device)
            logits = self.model(**enc, decoder_input_ids=dec).logits[:, 0, self.labels]
            out += torch.softmax(logits.float(), -1)[:, 1].tolist()
        back = [0.0] * len(out)
        for j, p in zip(order, out):
            back[j] = p
        return back

    def score(self, docs, claims):
        pairs, owner = [], []
        for k, (d, c) in enumerate(zip(docs, claims)):
            for ch in self.chunks(d):
                pairs.append((ch, c))
                owner.append(k)
        best = [0.0] * len(claims)
        for k, p in zip(owner, self._pairs(pairs)):
            best[k] = max(best[k], p)
        return best


def sentences(text, min_words=4):
    text = re.sub(r"[#*_`>|]+", " ", text)
    out = []
    for line in text.splitlines():
        for s in sent_tokenize(line.strip()):
            if len(s.split()) >= min_words:
                out.append(s.strip())
    return out
