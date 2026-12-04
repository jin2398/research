"""Encode image candidates and evaluate visual attribute agreement."""

from __future__ import annotations

from dataclasses import dataclass
from scipy.special import expit
from src.search.image_attribute_retrieval import probability
from src.search.review_dataset import file_hash
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
import json
import numpy as np
import torch

from . import constants as _stage_constants
from . import ranking as _stage_ranking


class _AttributeHeads(nn.Module):
    def __init__(self, dimension, counts):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(dimension, 128), nn.ReLU(), nn.Dropout(.18))
        self.heads = nn.ModuleList(nn.Linear(128, count) for count in counts)

    def forward(self, x):
        vector = self.hidden(x)
        return [head(vector) for head in self.heads]


def _inference(model, counts, datasets, cached, codes):
    evidence = {}
    for name, rows in datasets.items():
        vectors = torch.from_numpy(np.stack([cached[row.source] for row in rows])) * np.sqrt(len(cached[rows[0].source]))
        with torch.inference_mode():
            raw = model(vectors)
            # Favor the original ranker's signal where the new attribute head
            # has no observations for a class.
            scores = [F.log_softmax(logits / 1.35, dim=1).clamp_min(-7.).numpy() for logits in raw]
        counter = [value.numpy() for value in counts]
        all_results = []
        for i, row in enumerate(rows):
            attributes = codes[row.representatives]
            logits = np.column_stack([scores[j][i, attributes[:, j]] for j in range(3)])
            for j in range(3):
                missing = counter[j][attributes[:, j]] == 0
                logits[missing, j] = logits[~missing, j].mean() if (~missing).any() else 0.
            full = logits @ np.array([.95, .85, .65], dtype="float32")
            all_results.append(np.sqrt(probability(full / 1.4)))
        evidence[name] = all_results
    return evidence


def _label_evidence(model, counts, rows, vectors, group_codes):
    image = torch.from_numpy(np.stack([vectors[row.source] for row in rows])) * np.sqrt(model.hidden[0].in_features)
    with torch.inference_mode():
        result = model(image)
        marginals = []
        for value, support in zip(result, counts, strict=True):
            estimate = F.log_softmax(value / 1.35, dim=1).clamp_min(-7.).numpy()
            estimate[:, np.asarray(support) == 0] = -7.
            marginals.append(estimate)
    return sum(weight * values[:, group_codes[:, j]]
               for j, (weight, values) in enumerate(zip((.95, .85, .65), marginals, strict=True)))


@dataclass
class _fashion_clip_rerank_Query:
    key: str
    source: int
    candidates: np.ndarray
    groups: np.ndarray
    representatives: np.ndarray
    head: np.ndarray
    prior: np.ndarray
    confidence: np.ndarray
    relevant: set[str]


def _narrow_query(key, source, pool, head, expected, relevant, weight):
    order = np.argsort(-pool.cosine, kind="stable")
    _, first = np.unique(pool.groups[order], return_index=True)
    representatives = order[first]
    likely = np.argsort(-expected, kind="stable")[:8]
    visual = np.argsort(-pool.cosine[representatives], kind="stable")[:5]
    active = np.unique(np.r_[pool.groups[head], likely, visual])
    positions = np.flatnonzero(np.isin(pool.groups, active))
    groups = np.searchsorted(active, pool.groups[positions])
    prior = pool.cosine[positions] + weight * np.sqrt(expected[pool.groups[positions]])
    return _fashion_clip_rerank_Query(key, source, pool.rows[positions], groups, pool.rows[representatives[active]],
                 np.searchsorted(positions, head), prior, expected[active], relevant)


def _cached_vectors(fingerprint, builder):
    data = {}
    metadata_path = _stage_constants._EMBEDDINGS.with_suffix(".json")
    if metadata_path.is_file() and _stage_constants._EMBEDDINGS.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["weights_sha256"] == fingerprint["weights"] and metadata["vectors_sha256"] == file_hash(_stage_constants._EMBEDDINGS)):
            with np.load(_stage_constants._EMBEDDINGS, allow_pickle=False) as initial:
                data.update({builder.positions[pid]: vector for pid, vector in zip(initial["ids"], initial["vectors"], strict=True)})
    if _stage_constants._CACHE.is_file():
        with np.load(_stage_constants._CACHE, allow_pickle=False) as cache:
            if json.loads(str(cache["fingerprint"])) != fingerprint:
                raise ValueError("Cached FashionCLIP vectors belong to different model or catalog files")
            data.update(zip(cache["positions"], cache["vectors"], strict=True))
    return data


def _rank(row, score, *, limit, margin, cap):
    result = row.head.copy()
    _, first = np.unique(row.groups[row.head], return_index=True)
    duplicate = np.setdiff1d(np.arange(len(result)), first)
    available = ~np.isin(np.arange(len(score)), result)
    counts = np.bincount(row.groups[result], minlength=len(row.confidence))
    for _ in range(limit):
        best = None
        allowed = available & (counts[row.groups] < cap)
        for slot in duplicate:
            current = row.head[slot]
            options = np.flatnonzero(allowed & (row.groups != row.groups[current]) & (score > score[current] + margin))
            if not len(options):
                continue
            index = options[score[options].argmax()]
            delta = _stage_constants._DISCOUNT[slot] * (score[index] - score[current])
            if best is None or delta > best[0]:
                best = (delta, slot, index)
        if best is None:
            break
        _, slot, index = best
        result[slot] = index
        duplicate = duplicate[duplicate != slot]
        available[index] = False
        counts[row.groups[index]] += 1
        counts[row.groups[row.head[slot]]] -= 1
    return result


def _fashion_scores(rows, data):
    return [np.stack([data[pid] for pid in row.representatives]) @ data[row.source] for row in rows]


def _prompts(product):
    category = str(product["category_small"]).lower()
    color = str(product["color"]).lower()
    pattern = str(product["pattern"]).lower()
    pattern = _stage_constants._PATTERNS.get(pattern, pattern)
    return (f"a fashion catalog photo of {category}", f"a fashion catalog photo of {color} clothing",
            f"a close-up of clothing with {pattern}", f"a fashion catalog photo of {color} {category} with {pattern}")


def _predict(model, data):
    center, scale, coefficient = model
    return expit(((data - center) / scale) @ coefficient[1:] + coefficient[0])


class _VisionPrefix(nn.Module):
    def __init__(self, vision):
        super().__init__()
        self.embeddings = vision.embeddings
        self.norm = vision.pre_layrnorm
        self.layers = vision.encoder.layers[:-1]

    def forward(self, pixels):
        hidden = self.norm(self.embeddings(pixels))
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=None, causal_attention_mask=None)[0]
        return hidden


class _LoRALinear(nn.Module):
    def __init__(self, layer, rank=8):
        super().__init__()
        self.layer = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = 2.

    def forward(self, values):
        return self.layer(values) + self.scale * self.up(self.down(values))


class _VisionTail(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.layer = clip.vision_model.encoder.layers[-1]
        self.norm = clip.vision_model.post_layernorm
        self.projection = clip.visual_projection
        self.query = _LoRALinear(self.layer.self_attn.q_proj)
        self.value = _LoRALinear(self.layer.self_attn.v_proj)

    def forward(self, hidden):
        layer = self.layer
        attention = layer.self_attn
        normalized = layer.layer_norm1(hidden)
        batch = len(hidden)

        def split(projected):
            return projected.reshape(batch, -1, attention.num_heads, attention.head_dim).transpose(1, 2)

        # Only the CLS output is read after the last block. The other tokens
        # still supply keys and values for the CLS attention calculation.
        query = split(self.query(normalized[:, :1]))
        key = split(attention.k_proj(normalized))
        value = split(self.value(normalized))
        cls = F.scaled_dot_product_attention(query, key, value).reshape(batch, 1, -1)
        pooled = hidden[:, :1] + attention.out_proj(cls)
        pooled = pooled + layer.mlp(layer.layer_norm2(pooled))
        return F.normalize(self.projection(self.norm(pooled[:, 0])), dim=-1)


def _embeddings(encoder, hidden):
    with torch.no_grad():
        encoded = [encoder(torch.from_numpy(hidden[start:start+32].copy())).numpy()
                   for start in range(0, len(hidden), 32)]
    return np.vstack(encoded)


def _state(encoder):
    return {name: p for name, p in encoder.named_parameters() if p.requires_grad}


def _load_state(encoder, weights):
    params = _state(encoder)
    if params.keys() != weights.keys():
        raise ValueError("Adapter parameter names differ")
    with torch.no_grad():
        for name, value in params.items():
            value.copy_(weights[name])


class _FashionEncoder:
    def __init__(self, experiment):
        import onnxruntime as ort

        self.experiment = experiment
        self.signature = {name: file_hash(_stage_constants._fashionsiglip_rank_MODEL_DIR / name) for name in _stage_constants._MODEL_FILES}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 5
        options.inter_op_num_threads = 1
        self.vision = ort.InferenceSession(str(_stage_constants._fashionsiglip_rank_MODEL_DIR / _stage_constants._MODEL_FILES[0]), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.text = ort.InferenceSession(str(_stage_constants._fashionsiglip_rank_MODEL_DIR / _stage_constants._MODEL_FILES[1]), sess_options=options,
                                         providers=["CPUExecutionProvider"])
        config = _stage_ranking._read_json(_stage_constants._fashionsiglip_rank_MODEL_DIR / "preprocessor_config.json")
        if (config["size"] != {"height": 224, "width": 224} or config["image_mean"] != [.5] * 3
                or config["image_std"] != [.5] * 3 or config["resample"] != 3):
            raise ValueError("The published vision preprocessing parameters differ")
        self.tokenizer = Tokenizer.from_file(str(_stage_constants._fashionsiglip_rank_MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=64)
        self.tokenizer.enable_padding(length=64, pad_id=1, pad_token="</s>")

    @staticmethod
    def normalize(values):
        length = np.linalg.norm(values, axis=1, keepdims=True)
        if not np.isfinite(length).all() or (length <= 1e-7).any() or values.shape[1] != 768:
            raise ValueError("The new encoder returned invalid embeddings")
        return values / length



    def text_bank(self):
        builder = self.experiment.builder
        codes = builder.original.catalog.codes
        descriptions = [{}, {}, {}]
        for product, row in zip(self.experiment.products, codes, strict=True):
            tags = _prompts(product)[:3]
            for field, code in enumerate(row):
                descriptions[field].setdefault(code, tags[field])
        items = sorted({text for values in descriptions for text in values.values()})
        vectors = {}
        for i in range(0, len(items), 40):
            texts = items[i:i + 40]
            inputs = np.asarray([row.ids for row in self.tokenizer.encode_batch(texts)], dtype=np.int64)
            data = self.normalize(self.text.run(["text_embeds"], {"input_ids": inputs})[0])
            vectors.update(zip(texts, data, strict=True))
        return [np.stack([vectors[values[j]] for j in range(len(values))]) for values in descriptions]


class _ExemplarBank:
    def __init__(self, rows, vectors, codes):
        self.rows, self.vectors, self.codes = rows, vectors, codes

    def scores(self, source, image, query_codes, *, contextual=False):
        active = self.rows != source
        cosine = self.vectors[active] @ image
        similarities = np.exp((cosine - cosine.max()) / .045)
        corrected = []
        for i, selected in enumerate(query_codes.T):
            width = max(int(self.codes[:, i].max(initial=0)), int(selected.max(initial=0))) + 1
            labels = self.codes[active, i]
            counts = np.bincount(labels, minlength=width)
            totals = np.bincount(labels, weights=similarities, minlength=width)
            known = counts > 0
            logits = np.log((totals / counts.clip(1)).clip(1e-6))
            logits -= logits[known].mean()
            corrected.append(np.where(known[selected], logits[selected], 0.).clip(-4., 4.))
        basic = np.column_stack(corrected)
        if not contextual:
            return basic, None
        matches = self.codes[active, None, :] == query_codes[None, :, :]
        exact_match = matches.all(axis=2)
        amount = (similarities[:, None] * exact_match).sum(axis=0)
        count = exact_match.sum(axis=0)
        relative = []
        for i in range(3):
            other = (i+1) % 3, (i+2) % 3
            context = matches[:, :, other[0]] & matches[:, :, other[1]]
            seen = context.sum(axis=0)
            base_rate = (count + .5) / (seen + 2.)
            total = (similarities[:, None] * context).sum(axis=0)
            smooth = .20
            posterior = (amount + smooth * base_rate) / (total + smooth)
            relative.append(np.where(seen >= 2, np.log(posterior / base_rate), 0.).clip(-3., 3.))
        return basic, np.column_stack(relative)


def _evidence_for(experiment, row, image, bank, *, exemplar=None, source=None, contextual=False):
    ids = np.asarray([experiment.builder.positions[pid] for pid in row.ids])
    groups = np.full(len(row.group_sizes), -1, dtype=np.int64)
    groups[row.groups] = experiment.group_for_row[ids]
    if (groups < 0).any():
        raise ValueError("A group is missing from the fashion evidence")
    codes = experiment.codes[groups]
    log_scores = []
    for field, labels in enumerate(bank):
        score = labels @ image / .075
        log_scores.append(np.log(probability(score).clip(1e-8))[codes[:, field]])
    data = np.column_stack(log_scores)
    total = data @ [1.1, 1., 1.]
    if exemplar is None:
        return np.column_stack((data, total)), probability(total / 1.5)
    likeness, context = exemplar.scores(source, image, codes, contextual=contextual)
    combined = total + .55 * likeness.sum(1)
    if context is not None:
        combined += .45 * context.sum(1)
        return np.column_stack((data, total, likeness, context)), probability(combined / 1.5)
    return np.column_stack((data, total, likeness)), probability(combined / 1.5)
