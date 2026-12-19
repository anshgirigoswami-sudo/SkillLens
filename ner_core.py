"""
ner_core.py  -  shared code for Project 31 (Resume NER with BiLSTM).

Used by BOTH the Colab notebook (training) and the VS Code app (inference),
so tokenisation / model definition can never drift apart.
"""
import re
import pickle
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# --------------------------------------------------------------------------
# 1. Tokenisation
# --------------------------------------------------------------------------
# keeps  C++  C#  node.js  scikit-learn  a.b@mail.com  as ONE token; keeps "\n" as a token
TOKEN_RE = re.compile(r"[\w+#]+(?:[.\-/@][\w+#]+)*|\n|[^\w\s]")
CHUNK = 100          # tokens per training / inference window
MAX_CHARS = 20       # max characters kept per token for the char encoder
SKILL_SEPS = {",", ";", "|", "\n", "•", "●", "▪", "◦", "·", "\u2022"}


def tokenize(text):
    """Return (tokens, spans). spans[i] = (start_char, end_char) in `text`."""
    toks, spans = [], []
    for m in TOKEN_RE.finditer(text):
        t = m.group()
        if t == "\n" and (not toks or toks[-1] == "\n"):
            continue                      # collapse blank lines, skip leading newline
        toks.append(t)
        spans.append(m.span())
    return toks, spans


def chunks(seq, size=CHUNK):
    return [seq[i:i + size] for i in range(0, len(seq), size)]


# --------------------------------------------------------------------------
# 2. Encoding / batching
# --------------------------------------------------------------------------
def encode_chunk(tokens, w2i, c2i):
    w = [w2i.get(t.lower(), 1) for t in tokens]                       # 1 = <unk>
    c = [[c2i.get(ch, 1) for ch in t[:MAX_CHARS]] for t in tokens]
    return w, c


def collate_batch(items):
    """items: list of (word_ids, char_ids, tag_ids_or_None) -> tensors W, C, Y"""
    B = len(items)
    T = max(len(it[0]) for it in items)
    L = max(len(ch) for it in items for ch in it[1])
    W = torch.zeros(B, T, dtype=torch.long)
    C = torch.zeros(B, T, L, dtype=torch.long)
    Y = torch.full((B, T), -100, dtype=torch.long)
    for i, (w, c, y) in enumerate(items):
        W[i, :len(w)] = torch.tensor(w)
        for j, ch in enumerate(c):
            C[i, j, :len(ch)] = torch.tensor(ch)
        if y is not None:
            Y[i, :len(y)] = torch.tensor(y)
    return W, C, Y


# --------------------------------------------------------------------------
# 3. Model: word emb (+ char-CNN) -> (Bi)LSTM -> dropout -> linear (softmax per token)
# --------------------------------------------------------------------------
class Tagger(nn.Module):
    def __init__(self, n_words, n_chars, n_tags, bidir=True, use_char=True,
                 wdim=100, cdim=30, cfilters=50, hidden=128, dropout=0.5):
        super().__init__()
        self.use_char = use_char
        self.wemb = nn.Embedding(n_words, wdim, padding_idx=0)
        if use_char:
            self.cemb = nn.Embedding(n_chars, cdim, padding_idx=0)
            self.cnn = nn.Conv1d(cdim, cfilters, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(wdim + (cfilters if use_char else 0), hidden,
                            batch_first=True, bidirectional=bidir)
        self.out = nn.Linear(hidden * (2 if bidir else 1), n_tags)

    def forward(self, W, C):
        B, T = W.shape
        x = self.wemb(W)                                            # B,T,wdim
        if self.use_char:
            L = C.shape[2]
            c = self.cemb(C.view(B * T, L)).transpose(1, 2)         # B*T,cdim,L
            c = torch.relu(self.cnn(c)).max(dim=2).values           # B*T,cfilters
            x = torch.cat([x, c.view(B, T, -1)], dim=-1)
        lengths = (W != 0).sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(self.drop(x), lengths, batch_first=True,
                                      enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=T)
        return self.out(self.drop(h))                               # B,T,n_tags (logits)


# --------------------------------------------------------------------------
# 4. Loading + inference
# --------------------------------------------------------------------------
def load_model(model_path="ner_model.pt", vocab_path="vocab.pkl", device="cpu"):
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    model = Tagger(len(vocab["w2i"]), len(vocab["c2i"]), len(vocab["t2i"]), **vocab["cfg"])
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    return model, vocab


@torch.no_grad()
def predict_tags(tokens, model, vocab, device="cpu"):
    tags = []
    for ch in chunks(tokens):
        w, c = encode_chunk(ch, vocab["w2i"], vocab["c2i"])
        W, C, _ = collate_batch([(w, c, None)])
        pred = model(W.to(device), C.to(device)).argmax(-1)[0].cpu().tolist()
        tags += [vocab["i2t"][i] for i in pred]
    return tags


def decode_entities(text, spans, tags):
    """BIO tags -> list of {label, start, end, text} using original character offsets."""
    ents, cur = [], None
    for (s, e), tag in zip(spans, tags):
        if tag == "O":
            if cur:
                ents.append(cur)
                cur = None
            continue
        prefix, lab = tag.split("-", 1)
        if prefix == "B" or cur is None or cur["label"] != lab:
            if cur:
                ents.append(cur)
            cur = {"label": lab, "start": s, "end": e}
        else:
            cur["end"] = e
    if cur:
        ents.append(cur)
    for x in ents:
        x["text"] = " ".join(text[x["start"]:x["end"]].split())
    return [x for x in ents if x["text"]]


def extract_entities(text, model, vocab, device="cpu"):
    toks, spans = tokenize(text)
    if not toks:
        return []
    return decode_entities(text, spans, predict_tags(toks, model, vocab, device))


def group_entities(ents):
    """list of entities -> {label: [unique texts]}"""
    out = {}
    for e in ents:
        lst = out.setdefault(e["label"], [])
        if e["text"].lower() not in {x.lower() for x in lst}:
            lst.append(e["text"])
    return out


# --------------------------------------------------------------------------
# 5. PDF -> text
# --------------------------------------------------------------------------
_OCR_ENGINE = None


def _needs_ocr(text):
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 40:
        return True
    readable = sum(char.isalnum() for char in compact)
    return readable / len(compact) < 0.55


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as error:
            raise RuntimeError(
                "Scanned PDFs require the rapidocr-onnxruntime dependency."
            ) from error
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def pdf_to_text(file_or_path):
    import io
    import os
    import pdfplumber
    if isinstance(file_or_path, (str, os.PathLike)):
        pdf_source = str(file_or_path)
        ocr_source = pdf_source
    else:
        if hasattr(file_or_path, "getvalue"):
            ocr_source = file_or_path.getvalue()
        elif isinstance(file_or_path, (bytes, bytearray)):
            ocr_source = bytes(file_or_path)
        else:
            position = file_or_path.tell()
            file_or_path.seek(0)
            ocr_source = file_or_path.read()
            file_or_path.seek(position)
        pdf_source = io.BytesIO(ocr_source)

    parts, pages_needing_ocr = [], []
    with pdfplumber.open(pdf_source) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            parts.append(text)
            if _needs_ocr(text):
                pages_needing_ocr.append(i)

    if pages_needing_ocr:
        for i, text in _ocr_pdf_pages(ocr_source, pages_needing_ocr).items():
            parts[i] = text
    return "\n".join(parts)


def _ocr_pdf_pages(pdf_source, page_indices):
    import io

    import pypdfium2 as pdfium

    engine = _get_ocr_engine()
    document = pdfium.PdfDocument(pdf_source)
    results = {}
    try:
        for index in page_indices:
            page = document[index]
            bitmap = page.render(scale=2)
            image = bitmap.to_pil()
            try:
                with io.BytesIO() as image_buffer:
                    image.save(image_buffer, format="PNG")
                    ocr_results, _ = engine(image_buffer.getvalue())
                results[index] = "\n".join(item[1] for item in (ocr_results or []))
            finally:
                image.close()
                bitmap.close()
                page.close()
    finally:
        document.close()
    return results


# --------------------------------------------------------------------------
# 6. Skills: cleaning + embedding based matching
# --------------------------------------------------------------------------
def split_skills(text):
    """'Languages: Python, Java | SQL' -> ['Python', 'Java', 'SQL']"""
    out = []
    for p in re.split(r"[,;|\n•●▪◦·]+|\s{2,}", text):
        if ":" in p:
            p = p.split(":")[-1]
        p = p.strip(" \t.-–()[]•")
        if len(p) > 1 and len(p.split()) <= 6:
            out.append(p)
    return out


def skills_from_entities(ents):
    seen, out = set(), []
    for e in ents:
        if e["label"] == "Skills":
            for s in split_skills(e["text"]):
                if s.lower() not in seen:
                    seen.add(s.lower())
                    out.append(s)
    return out


def skills_from_labeled_text(text):
    seen, out = set(), []
    in_skills_section = False
    skill_sections = {
        "skills", "required skills", "technical skills", "core skills",
        "key skills", "accounting skills", "core competencies",
        "professional skills", "skills and abilities", "skills abilities",
        "technical competencies", "key competencies", "competencies",
        "areas of expertise", "accounting software", "computer skills",
        "technical proficiencies", "areas of strength",
    }
    other_sections = {
        "experience", "work experience", "professional experience", "work history",
        "employment", "employment history", "education", "summary", "profile",
        "professional summary", "career summary", "objective", "qualifications",
        "certifications", "certification", "licenses", "projects", "achievements",
        "references", "volunteer experience", "interests", "preferred skills",
        "soft skills",
    }

    def add_skills(value):
        for skill in split_skills(value):
            key = skill.casefold()
            if key not in seen:
                seen.add(key)
                out.append(skill)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        is_heading = line.startswith("#")
        if is_heading:
            line = line.lstrip("#").strip()

        label, separator, value = line.partition(":")
        normalized_label = re.sub(r"[^a-z0-9]+", " ", label.casefold()).strip()
        if normalized_label in skill_sections:
            if separator and value.strip():
                add_skills(value)
                in_skills_section = False
            else:
                in_skills_section = True
            continue
        if is_heading or normalized_label in other_sections:
            in_skills_section = False
            continue

        if in_skills_section:
            bullet = line
            while bullet.startswith(("-", "*", "•", "▪", "●", "◦")):
                bullet = bullet[1:].strip()
            add_skills(bullet)

    return out


def skills_from_text_matches(text, jd_skills):
    normalized_text = re.sub(r"[\W_]+", " ", text.casefold()).strip()
    aliases = {
        "financial accounting": ("accounting",),
        "bookkeeping": ("book keeping",),
        "general ledger accounting": ("general ledger", "ledger accounting"),
        "accounts payable": ("account payable", "payables"),
        "accounts receivable": ("account receivable", "receivables"),
        "bank reconciliation": ("bank reconciliations",),
        "account reconciliation": ("account reconciliations",),
        "journal entries": ("journal entry",),
        "financial reporting": ("financial reports",),
        "microsoft excel": ("ms excel", "excel"),
        "quickbooks": ("quick books",),
        "tax return preparation": ("tax preparation", "tax returns"),
        "payroll management": ("payroll",),
    }
    found = []
    seen = set()
    for skill in jd_skills:
        key = skill.casefold()
        if key in seen:
            continue
        alternatives = re.split(r"\s+or\s+", skill, flags=re.IGNORECASE)
        alternatives.extend(aliases.get(key, ()))
        for alternative in alternatives:
            normalized_alternative = re.sub(r"[\W_]+", " ", alternative.casefold()).strip()
            if not normalized_alternative:
                continue
            pattern = r"(?<!\w)" + re.escape(normalized_alternative) + r"(?!\w)"
            if re.search(pattern, normalized_text):
                found.append(skill)
                seen.add(key)
                break
    return found


_EMBEDDER = None


def get_embedder(name="sentence-transformers/all-MiniLM-L6-v2"):
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer(name)
    return _EMBEDDER


def match_skills(resume_skills, jd_skills, threshold=0.65, embedder=None):
    """For every JD skill find the most similar resume skill (cosine on embeddings)."""
    if not jd_skills:
        return {"score": 0.0, "matched": [], "missing": []}
    if not resume_skills:
        return {"score": 0.0, "matched": [], "missing": list(jd_skills)}
    emb = embedder or get_embedder()
    R = emb.encode(list(resume_skills), normalize_embeddings=True)
    J = emb.encode(list(jd_skills), normalize_embeddings=True)
    sims = J @ R.T
    lower = {r.lower(): r for r in resume_skills}
    matched, missing = [], []
    for i, j in enumerate(jd_skills):
        if j.lower() in lower:                                  # exact match
            matched.append((j, lower[j.lower()], 1.0))
            continue
        k = int(sims[i].argmax())
        sc = float(sims[i, k])
        if sc >= threshold:
            matched.append((j, resume_skills[k], round(sc, 2)))
        else:
            missing.append(j)
    return {"score": len(matched) / len(jd_skills), "matched": matched, "missing": missing}


def rank_resumes(resume_skills_by_name, jd_skills, threshold=0.65, embedder=None):
    rows = []
    for name, skills in resume_skills_by_name.items():
        r = match_skills(skills, jd_skills, threshold, embedder)
        rows.append({"candidate": name, "score": r["score"], "matched": r["matched"],
                     "missing": r["missing"], "n_skills": len(skills)})
    rows.sort(key=lambda r: (-r["score"], -r["n_skills"]))
    return rows


# --------------------------------------------------------------------------
# 7. Privacy helper
# --------------------------------------------------------------------------
PII_LABELS = {"Name", "Email_Address", "Location"}


def redact(grouped):
    """Replace personal fields with a placeholder before showing / exporting."""
    return {k: (["[REDACTED]"] if k in PII_LABELS else v) for k, v in grouped.items()}
