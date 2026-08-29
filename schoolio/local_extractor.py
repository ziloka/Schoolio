from __future__ import annotations

import os
import re

import numpy as np
import tiktoken
from pydantic import BaseModel
from tinygrad import Tensor, dtypes, nn
from tinygrad.nn import Embedding, LayerNorm, Linear

from schoolio.schedule_detection import GradedItem

MODEL_FILENAME = "local_extractor_weights.npz"


def build_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("r50k_base")


def decode_tokens(token_ids: list[int], tokenizer: tiktoken.Encoding) -> str:
    return tokenizer.decode(token_ids)


# ─── Model ────────────────────────────────────────────────────────────────────


class TransformerEncoderBlock:
    def __init__(self, dim: int, num_heads: int):
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.ln1 = LayerNorm(dim)
        self.qkv = Linear(dim, dim * 3)
        self.proj = Linear(dim, dim)

        self.ln2 = LayerNorm(dim)
        self.ffn1 = Linear(dim, dim * 4)
        self.ffn2 = Linear(dim * 4, dim)

    def __call__(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        residual = x
        x = self.ln1(x)
        batch, seq, dim = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch, seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        x = Tensor.scaled_dot_product_attention(q, k, v, mask).transpose(1, 2).reshape(batch, seq, dim)
        x = self.proj(x)
        x = residual + x

        residual = x
        x = self.ln2(x)
        x = self.ffn1(x).relu()
        x = self.ffn2(x)
        x = residual + x
        return x


class TinyExtractorModel:
    def __init__(
        self,
        vocab_size: int = 50257,
        dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 512,
    ):
        self.max_seq_len = max_seq_len
        self.token_embed = Embedding(vocab_size, dim)
        self.pos_embed = Embedding(max_seq_len, dim)
        self.blocks = [TransformerEncoderBlock(dim, num_heads) for _ in range(num_layers)]
        self.ln_f = LayerNorm(dim)
        self.head = Linear(dim, 1)

    def __call__(self, tokens: Tensor) -> Tensor:
        batch, seq = tokens.shape
        assert self.max_seq_len >= seq, f"Sequence length {seq} exceeds max {self.max_seq_len}"

        x = self.token_embed(tokens)
        positions = Tensor.arange(0, seq).reshape(1, seq).expand(batch, seq).realize()
        x = x + self.pos_embed(positions)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits.squeeze(-1)

    def get_parameters(self):
        params = []
        for attr in ("token_embed", "pos_embed", "blocks", "ln_f", "head"):
            obj = getattr(self, attr)
            if isinstance(obj, list):
                for item in obj:
                    for p in nn.state.get_parameters(item):
                        params.append(p)
            else:
                for p in nn.state.get_parameters(obj):
                    params.append(p)
        return params


# ─── Post-processing ──────────────────────────────────────────────────────────


_DATE_MMDD = re.compile(r"\b(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])\b")
_MONTH_NAMES = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE_LONG = re.compile(rf"\b{_MONTH_NAMES}\s+\d{{1,2}}(?:[,\s]\d{{2,4}})?", re.IGNORECASE)
_DATE_DAY_MONTH = re.compile(rf"\b\d{{1,2}}\s+{_MONTH_NAMES}\b", re.IGNORECASE)
_DATE_SHORT = re.compile(r"\b\d{1,2}/\d{1,2}\b")

_TYPE_KEYWORDS = {
    "exam": "exam",
    "midterm": "exam",
    "final": "exam",
    "quiz": "quiz",
    "homework": "homework",
    "hw": "homework",
    "assignment": "assignment",
    "project": "project",
    "paper": "paper",
    "essay": "essay",
    "lab": "lab",
    "discussion": "discussion",
    "participation": "participation",
    "presentation": "project",
}


def _detect_type(text: str) -> str:
    text_lower = text.lower()
    seen = []
    for keyword, label in _TYPE_KEYWORDS.items():
        if keyword in text_lower:
            seen.append(label)
    if not seen:
        return "assignment"
    return seen[0]


def _detect_dates(text: str) -> list[str]:
    matches = _DATE_MMDD.findall(text)
    dates = [f"{m[0]}/{m[1]}" for m in matches]

    month_names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    for lm in _DATE_LONG.findall(text):
        lm = lm.strip()
        parts = re.split(r"[,\s]+", lm)
        if len(parts) >= 2:
            try:
                month_str = parts[0][:3].lower()
                month_num = month_names.index(month_str) + 1
                day = int(re.findall(r"\d+", parts[1])[0])
                date = f"{month_num}/{day}"
                if date not in dates:
                    dates.append(date)
            except (ValueError, IndexError):
                pass

    for dm in _DATE_DAY_MONTH.findall(text):
        dm = dm.strip()
        parts = dm.split()
        if len(parts) == 2:
            try:
                day = int(re.findall(r"\d+", parts[0])[0])
                month_str = parts[1][:3].lower()
                month_num = month_names.index(month_str) + 1
                date = f"{month_num}/{day}"
                if date not in dates:
                    dates.append(date)
            except (ValueError, IndexError):
                pass

    for sm in _DATE_SHORT.findall(text):
        if sm not in dates:
            dates.append(sm)
    return dates


def _extract_course_code(text: str) -> str:
    m = re.search(r"\b([A-Z]{2,6}\s*\d{3,4})\b", text)
    return m.group(1).replace(" ", "") if m else ""


class _Candidate(BaseModel):
    name: str
    dates: list[str]
    type: str
    start: int
    end: int
    anchor: bool

    @staticmethod
    def defaults() -> _Candidate:
        return _Candidate(name="", dates=[], type="assignment", start=-1, end=-1, anchor=False)


def postprocess_lines(line_texts: list[str], course_code: str = "") -> list[GradedItem]:
    """Build GradedItems from candidate lines, pairing each line with the next
    line that contains a date (within a few lines)."""
    entries: list[_Candidate] = []
    for line in line_texts:
        dates = _detect_dates(line)
        item_type = _detect_type(line)
        anchor = bool(dates)

        name = line
        for d in dates:
            name = name.replace(d, "").strip()
        for sep in [" - ", " | ", "  ", "- ", "–", "—"]:
            name = name.replace(sep, " ")
        name = re.sub(
            r"\b(?:due|friday|monday|tuesday|wednesday|thursday|saturday|sunday|by|at|pm|am|class|instructor|feedback)\b",
            " ",
            name,
            flags=re.IGNORECASE,
        )
        name = re.sub(r"\b\d{1,2}/\d{1,2}\b", "", name)
        name = re.sub(r"\s*[|:;,-]\s*", " ", name)
        name = re.sub(r"\s+", " ", name)
        name = name.strip(" .,;-)")
        if len(name) < 3 and not anchor:
            name = ""
        entries.append(_Candidate(name=name, dates=dates, type=item_type, start=0, end=0, anchor=anchor))

    items: list[GradedItem] = []
    seen_names: set[str] = set()

    for i, entry in enumerate(entries):
        name = entry.name
        if not name:
            continue
        if not entry.anchor:
            due_date = None
            for j in range(i, min(i + 4, len(entries))):
                if entries[j].anchor and entries[j].dates:
                    due_date = entries[j].dates[0]
                    break
            if due_date is None:
                continue
        else:
            due_date = entry.dates[0]

        name_lower = name.lower()
        if name_lower in seen_names:
            continue
        if re.fullmatch(r"(?:\d+|[a-z]+)", name_lower):
            continue
        seen_names.add(name_lower)
        if len(name) > 80:
            name = name[:80]
        items.append(GradedItem(name=name, due_date=due_date, type=entry.type, course_code=course_code))
    return items


# ─── High-level API ──────────────────────────────────────────────────────────


class LocalExtractor:
    def __init__(
        self,
        model_path: str | None = None,
        threshold: float = 0.5,
        window_size: int = 512,
        stride: int = 384,
    ):
        self.tokenizer = build_tokenizer()
        self.model = TinyExtractorModel()
        self.threshold = threshold
        self.window_size = min(window_size, self.model.max_seq_len)
        self.stride = stride
        if model_path:
            self.load(model_path)

    def load(self, path: str) -> None:
        data = np.load(path)
        for name, param in nn.state.get_state_dict(self.model).items():
            if name in data:
                param.assign(Tensor(data[name]))

    def save(self, path: str) -> None:
        state_np = {k: v.numpy() for k, v in nn.state.get_state_dict(self.model).items()}
        np.savez_compressed(path, **state_np)

    def predict(self, text: str) -> Tensor:
        tokens = self.tokenizer.encode_ordinary(text)
        if len(tokens) > self.model.max_seq_len:
            tokens = tokens[: self.model.max_seq_len]
        token_tensor = Tensor([tokens], dtype=dtypes.int32)
        logits = self.model(token_tensor)
        return logits

    def predict_lines(self, text: str) -> list[str]:
        tokens = self.tokenizer.encode_ordinary(text)
        lines = text.split("\n")
        if len(lines) > 1 and not lines[-1].strip():
            lines = lines[:-1]

        token_starts = self._token_starts(text, tokens)
        line_to_tokens = self._map_lines_to_tokens(lines, text, token_starts)

        n_tokens = len(tokens)

        if n_tokens <= self.window_size:
            return self._classify_lines_single(tokens, lines, line_to_tokens)

        return self._classify_lines_sliding(tokens, lines, line_to_tokens, token_starts)

    def _token_starts(self, text: str, tokens: list[int]) -> list[int]:
        starts: list[int] = []
        pos = 0
        for t in tokens:
            decoded = self.tokenizer.decode([t])
            start = text.find(decoded, pos)
            if start == -1:
                start = pos
            starts.append(start)
            pos = start + max(len(decoded), 1)
        return starts

    def _map_lines_to_tokens(
        self, lines: list[str], text: str, token_starts: list[int]
    ) -> list[list[int]]:
        result: list[list[int]] = []
        for line_text in lines:
            line_start = text.find(line_text)
            if line_start < 0:
                result.append([])
                continue
            idxs = [
                i
                for i, s in enumerate(token_starts)
                if s >= line_start and s < line_start + len(line_text)
            ]
            result.append(idxs)
        return result

    def _classify_lines_single(
        self, tokens: list[int], lines: list[str], line_to_tokens: list[list[int]]
    ) -> list[str]:
        tensor = Tensor([tokens], dtype=dtypes.int32)
        probs = self.model(tensor).sigmoid().numpy()[0]

        prob_lines: list[tuple[str, float]] = []
        for i, line_text in enumerate(lines):
            idxs = line_to_tokens[i]
            if not idxs:
                prob_lines.append((line_text, 0.0))
            else:
                prob_lines.append((line_text, float(probs[idxs].max())))

        adaptive = self._adaptive_threshold(prob_lines)
        return [line.strip() for line, p in prob_lines if p >= adaptive]

    def _classify_lines_sliding(
        self,
        tokens: list[int],
        lines: list[str],
        line_to_tokens: list[list[int]],
        token_starts: list[int],
    ) -> list[str]:
        n_tokens = len(tokens)
        kept: list[tuple[int, str]] = []
        seen: set[str] = set()

        for chunk_start in range(0, n_tokens, self.stride):
            chunk_end = min(chunk_start + self.window_size, n_tokens)
            chunk_tokens = tokens[chunk_start:chunk_end]
            tensor = Tensor([chunk_tokens], dtype=dtypes.int32)
            probs = self.model(tensor).sigmoid().numpy()[0]

            chunk_abs = set(range(chunk_start, chunk_end))
            chunk_probs: list[tuple[str, float]] = []

            for i, line_text in enumerate(lines):
                overlapping = [j for j in line_to_tokens[i] if j in chunk_abs]
                if not overlapping:
                    continue
                rel = [j - chunk_start for j in overlapping]
                chunk_probs.append((line_text, float(probs[rel].max())))

            if not chunk_probs:
                continue

            adaptive = self._adaptive_threshold(chunk_probs)
            for line_text, p in chunk_probs:
                if p >= adaptive and line_text.strip() not in seen:
                    stripped = line_text.strip()
                    seen.add(stripped)
                    kept.append((i, stripped))

        kept.sort(key=lambda x: x[0])
        return [line for _, line in kept]

    @staticmethod
    def _adaptive_threshold(prob_lines: list[tuple[str, float]]) -> float:
        max_p = max((p for _, p in prob_lines), default=0.0)
        return max(0.12, max_p * 0.45)

    def extract(self, text: str, course_code_hint: str = "") -> list[GradedItem]:
        keep_lines = self.predict_lines(text)
        course_code = course_code_hint or _extract_course_code(" ".join(keep_lines))
        return postprocess_lines(keep_lines, course_code)

    @staticmethod
    def default_model_path() -> str:
        return os.path.join(os.path.dirname(__file__), MODEL_FILENAME)
