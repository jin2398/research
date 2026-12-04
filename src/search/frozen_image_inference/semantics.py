"""Score visual candidates with learned attributes and catalog descriptions."""

from __future__ import annotations

from dataclasses import dataclass
from src.search.image_attribute_retrieval import probability
from torch import nn
from torch.nn import functional as F
import itertools
import numpy as np
import torch

from . import constants as _stage_constants
from . import ranking as _stage_ranking


def _rank_reference_embeddings(evaluation, rows, before, joint, policies):
    base, chosen, repair = policies
    records = []
    for source, slate, reps, v9_order, prior in evaluation:
        q = int(np.searchsorted(rows, source))
        gallery = np.searchsorted(rows, slate.rows[reps])
        groups = slate.groups[reps]
        proposals = reps[~np.isin(groups, slate.groups[v9_order])]
        scale = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** .5
        args = slate, v9_order, prior
        original, p0 = _choose_order(*args, _global_adjustment(prior, groups, before[gallery] @ before[q]),
                                               proposals, scale, **base["policy"])
        blended, p1 = _choose_order(*args, _global_adjustment(prior, groups, joint[gallery] @ joint[q]),
                                              proposals, scale, **chosen["policy"])
        value = (.45 * p0 + .55 * p1) / scale
        observed = _repair_coverage(slate, original, blended, value, **repair["policy"])
        records.append((source, slate, reps, observed, p1))
    return records


class _SharedEvidence:

    @torch.inference_mode()
    def groups(self, rows, cosine, vector):
        groups, index = np.unique(self.experiment.group_for_row[rows], return_inverse=True)
        similarity = np.full(len(groups), -1.)
        np.maximum.at(similarity, index, cosine)
        frozen, aligned = _attribute_scores(self.alignment, self.prototypes, vector)
        x, prior = _joint_caption_ranker_features(groups, similarity, vector, self.experiment.codes, frozen,
                                     aligned, self.words, self.experiment.builder.group_sizes)
        score = prior + self.head(torch.from_numpy((x - self.center) / self.spread)).numpy().ravel()
        # The same image, description and joint scores are defined on every split.
        signals = np.column_stack((x[:, :6], x[:, -3], np.log(probability(score).clip(1e-8))))
        return signals, index, probability(score)


def _new_groups(groups, cosine, order, semantic):
    """Try the best photo of up to three unseen groups at repeated slots."""
    ranked = groups[order]
    first = _cached_finish_first_positions(ranked, len(semantic))
    repeated = np.flatnonzero(first[ranked] < np.arange(len(order)))
    options = np.flatnonzero(first == len(order))
    selected = options[np.argsort(-semantic[options], kind="stable")[:3]]
    leaders = []
    for group in selected:
        candidates = np.flatnonzero(groups == group)
        leaders.append(candidates[np.argmax(cosine[candidates])])
    return np.repeat(repeated, len(leaders)), np.tile(np.asarray(leaders, dtype=np.int64), len(repeated))


def _aligned_tail_gain_actions_for(experiment, shared, rows, cosine, order, reference, query, vector, matched, relevant_count,
                *, allow_unseen, evidence=None):
    signals, groups, semantic = evidence if evidence is not None else shared.groups(rows, cosine, vector)
    extra = _new_groups(groups, cosine, order, semantic) if allow_unseen else None
    actions = _stage_ranking._action_table(experiment, rows, cosine, order, reference, query, matched, relevant_count,
                                  additional=extra)
    before = signals[groups[order[actions.positions]]]
    after = signals[groups[actions.products]]
    actions.features = np.column_stack((actions.features, before, after, after - before)).astype(np.float32)
    return actions


def _current_order_embeddings(records, rows, fresh, previous):
    decisions = []
    for source, slate, reps, order, prior in records:
        q = int(np.searchsorted(rows, source))
        c = np.searchsorted(rows, slate.rows[reps])
        adjustment = _global_adjustment(prior, slate.groups[reps], fresh[c] @ fresh[q])
        learned = _score_prior(prior, slate.v9, adjustment, .35, False)
        protected = _rearrange(order, slate.groups, prior, learned, slate.group_sizes, **previous["policy"])
        decisions.append((slate, reps, protected, prior, q, c))
    return decisions


@dataclass
class _Candidates:
    ids: np.ndarray
    groups: np.ndarray
    cosine: np.ndarray
    group_sizes: np.ndarray
    match: set[str]
    current: np.ndarray
    probability: np.ndarray
    caption_order: np.ndarray
    caption_probability: np.ndarray
    joint_order: np.ndarray
    joint_probability: np.ndarray
    attribute_probability: np.ndarray


def _cached_finish_first_positions(groups, count):
    result = np.full(count, len(groups), dtype=np.int64)
    np.minimum.at(result, groups, np.arange(len(groups)))
    return result


def _forecast(row, order, posterior, normalizer):
    groups = row.groups[order]
    dcg = _stage_constants._DISCOUNT[:len(order)] @ (posterior / normalizer)[groups]
    earliest = _cached_finish_first_positions(groups, len(posterior))
    seen = earliest < len(order)
    reciprocal = np.sum(posterior[seen] / (earliest[seen] + 1.))
    return np.array([dcg, reciprocal])


def _choices(row):
    size = len(row.probability)
    original = _cached_finish_first_positions(row.groups[row.current], size)
    original_types = original < len(row.current)
    normalizer = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, row.group_sizes)]) ** .65
    ensemble = .50 * row.probability + .30 * row.caption_probability + .20 * row.joint_probability
    broad = .60 * ensemble + .40 * row.attribute_probability
    proposed = [row.current, row.caption_order, row.joint_order]
    for posterior, delay in itertools.product((ensemble, broad), (0, 2)):
        proposed.append(_stage_ranking._assign_coverage(row, row.current, posterior, prefix=1, reciprocal=.3,
                                                    visual=.18, inertia=.055, normalization=.65, max_first_delay=delay))
    scores = np.argsort(-row.cosine, kind="stable")
    _, first = np.unique(row.groups[scores], return_index=True)
    leaders = scores[first]
    types = row.groups[leaders]
    support = (ensemble[types] >= .035) & (row.attribute_probability[types] >= .025) & ~original_types[types]
    for end, benefit in itertools.product((2, 5), (.28, .60)):
        proposed.append(_stage_ranking._restore(row.current, row.groups, leaders[support], ensemble, broad, normalizer,
                                     prefix=end, limit=1, benefit=benefit, margin=.009))
    revised = []
    for order in proposed:
        first = _cached_finish_first_positions(row.groups[order], size)
        if (first[original_types] >= len(order)).any():
            continue
        if not any(np.array_equal(order, other) for other, *_ in revised):
            measures = np.stack([_forecast(row, order, p, normalizer)
                                 for p in (row.probability, row.caption_probability, broad)])
            revised.append((order, measures, np.max(first[original_types] - original[original_types])))
    return revised


def _global_adjustment(prior, groups, scores):
    adjusted = np.zeros(len(prior), dtype=np.float32)
    posterior = probability(scores / .07) * prior[groups].sum()
    adjusted[groups] = np.log(posterior.clip(1e-8)) - np.log(prior[groups].clip(1e-8))
    return adjusted


def _repair_coverage(slate, old, candidate, value, *, budget, prefix, allow_drop, max_delay):
    old_groups = slate.groups[old]
    groups = slate.groups[candidate]
    _, original_first = np.unique(old_groups, return_index=True)
    missing = old[np.sort(original_first[~np.isin(old_groups[original_first], groups)])]
    _, first = np.unique(groups, return_index=True)
    protected = np.ones(len(candidate), dtype=bool)
    protected[np.setdiff1d(np.arange(len(candidate)), first)] = False
    if allow_drop:
        protected[~np.isin(groups, old_groups)] = False
    slots = np.flatnonzero(~protected & (np.arange(len(candidate)) >= prefix))
    if len(missing) > min(budget, len(slots)):
        return old
    output = candidate.copy()
    for row in missing:
        # Prefer a low-value repeated item and a later position when the
        # predicted loss is similar.
        replace = value[groups[slots]] / np.log2(slots + 2) + .025 / (slots + 1)
        found = int(replace.argmin())
        output[slots[found]] = row
        slots = np.delete(slots, found)
    if max_delay is not None:
        for slot in original_first:
            rank = np.flatnonzero(slate.groups[output] == old_groups[slot])[0]
            if rank > slot + max_delay:
                return old
    if not set(old_groups).issubset(slate.groups[output]):
        raise ValueError("A repair discarded a reference attribute group")
    return output


def _joint_caption_ranker_features(group, visual, image, codes, frozen, trained, words, catalog_sizes):
    selected_codes = codes[group]
    after = np.stack([field[selected_codes[:, i]] for i, field in enumerate(trained)], axis=1)
    prior = np.stack([field[selected_codes[:, i]] for i, field in enumerate(frozen)], axis=1)
    individual = np.array([field.max() for field in trained], dtype=np.float32)
    caption = words[group] @ image
    x = np.column_stack((after, prior, np.broadcast_to(individual, after.shape),
                         caption, visual, np.log1p(catalog_sizes[group]))).astype(np.float32)
    # Start from consistent visual plus attribute evidence. The fitted network
    # only has to learn which signals to trust when they disagree.
    base = visual / .075 + .35 * after.sum(axis=1) + 1.5 * caption
    return x, base.astype(np.float32)


def _prepare_signals(experiment, records, embeddings, photo_map, bank, learned):
    model, center, spread = learned
    signals = {key: [] for key in ("residual", "combined", "caption_only")}
    with torch.no_grad():
        for (slate, reps, _, order, current, _, trained, _, _), (photo, frozen) in zip(records, photo_map, strict=True):
            group = slate.groups[reps]
            catalog_groups = experiment.group_for_row[slate.rows[reps]]
            x, prior = _joint_caption_ranker_features(catalog_groups, slate.cosine[reps], embeddings[photo], experiment.codes,
                                frozen, trained, bank, experiment.builder.group_sizes)
            residual = model(torch.from_numpy((x - center) / spread)).numpy().reshape(-1)
            combined = probability(prior + residual)
            only_caption = (bank[catalog_groups] @ embeddings[photo]) / .07
            gains = {"residual": residual - residual.mean(),
                     "combined": np.log(combined.clip(1e-9)) - np.log(current[group].clip(1e-9)),
                     "caption_only": only_caption - only_caption.mean()}
            proposals = reps[~np.isin(group, slate.groups[order])]
            scale = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** .5
            for name, values in gains.items():
                delta = np.zeros(len(current), dtype=np.float32)
                delta[group] = values.clip(-4., 4.)
                signals[name].append((slate, order, current, delta, proposals, scale))
    return signals


def _first_positions(groups, count):
    first = np.full(count, len(groups), dtype=np.int64)
    np.minimum.at(first, groups, np.arange(len(groups)))
    return first


def _rearrange(order, groups, current, learned, sizes, *, prefix, limit, alpha, gap, maximum_delay, gamma):
    length = len(order)
    initial = _first_positions(groups[order], len(current))
    left, right = np.triu_indices(length, 1)
    both = left >= prefix
    left, right = left[both], right[both]
    norm = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, sizes)]) ** gamma
    base, second = current / norm, learned / norm
    discount = _stage_constants._DISCOUNT[left] - _stage_constants._DISCOUNT[right]
    sorted_order = order.copy()
    for _ in range(limit):
        proposed = groups[sorted_order]
        v1, v2 = base[proposed[right]] - base[proposed[left]], second[proposed[right]] - second[proposed[left]]
        gain = discount * ((1 - alpha) * v1 + alpha * v2)
        # Ask for positive learned support and avoid reversing the current
        # ranker's strongest disagreements.
        eligible = (v2 > 0.) & (v1 >= -.02) & (gain > gap)
        actions = np.flatnonzero(eligible)
        if not len(actions):
            break
        by_gain = actions[np.argsort(-gain[actions], kind="stable")]
        for slot in by_gain:
            i, j = left[slot], right[slot]
            if maximum_delay is not None:
                next_groups = proposed.copy()
                next_groups[i], next_groups[j] = next_groups[j], next_groups[i]
                if (_first_positions(next_groups, len(current)) > initial + maximum_delay).any():
                    continue
            sorted_order[i], sorted_order[j] = sorted_order[j], sorted_order[i]
            break
        else:
            break
    return sorted_order


def _representatives(slate, force=()):
    ordered = np.argsort(-slate.cosine, kind="stable")
    _, first = np.unique(slate.groups[ordered], return_index=True)
    reps = ordered[first]
    visual = np.argsort(-slate.cosine[reps], kind="stable")[:6]
    likely = np.argsort(-slate.v9, kind="stable")[:14]
    return reps[np.unique(np.r_[visual, likely, slate.groups[slate.head], force].astype(np.int64))]


def _score_prior(prior, v9, adjustment, influence, blend):
    score = np.log(prior.clip(1e-8))
    if blend:
        score = (1 - influence) * score + influence * np.log(v9.clip(1e-8))
    return probability(score + influence * adjustment)


def _choose_order(slate, old, prior, adjustment, proposals, scale, *, influence, rescue, delay, benefit, blend=False):
    revised = _score_prior(prior, slate.v9, adjustment, influence, blend)
    order = old
    if rescue:
        order = _stage_ranking._restore(old, slate.groups, proposals, prior, revised, scale,
                             prefix=3, limit=rescue, benefit=benefit, margin=.012)
    if delay != "fixed":
        order = _stage_ranking._assign_coverage(slate, order, revised, prefix=0, max_first_delay=delay,
                                           normalization=.35, visual=.25, inertia=.07, reciprocal=.35)
    return order, revised


class _TextAlignment(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.down = nn.Sequential(nn.Linear(dimension, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.17))
        self.up = nn.Linear(96, dimension * 3, bias=False)
        nn.init.zeros_(self.up.weight)

    def embeddings(self, source):
        correction = self.up(self.down(source * np.sqrt(source.shape[1]))).reshape(len(source), 3, -1)
        return F.normalize(source[:, None] + .15 * correction, dim=2)

    def forward(self, source, catalog):
        matched = self.embeddings(source)
        return [matched[:, field] @ descriptions.T / .065 for field, descriptions in enumerate(catalog)]


def _text_full_pool_representatives(slate):
    indices = np.argsort(-slate.cosine, kind="stable")
    _, first = np.unique(slate.groups[indices], return_index=True)
    return indices[first]


def _attribute_scores(model, prototypes, photo):
    image = torch.from_numpy(photo[None])
    frozen = [F.log_softmax(image @ text.T / .065, dim=1)[0].numpy() for text in prototypes]
    adapted = [F.log_softmax(value, dim=1)[0].numpy() for value in model(image, prototypes)]
    return frozen, adapted


def _pack_scores(codes, frozen, adapted):
    before, after = (np.stack([field[codes[:, j]] for j, field in enumerate(values)])
                     for values in (frozen, adapted))
    return {"absolute": after.sum(axis=0), "difference": (after - before).sum(axis=0),
            "color_pattern": (after[1:] - before[1:]).sum(axis=0)}


def _replay_latest(experiment, protected, vectors, model, prototypes, reference, *, metadata):
    records = []
    ranker = reference["policy"]
    if ranker["evidence"] != "difference":
        raise ValueError("This experiment expects the selected before/after text score")
    ids = experiment.builder.ids
    with torch.no_grad():
        for (slate, compared, earlier, prior, source, _), (pid, vector, blocked) in zip(
                protected, metadata, strict=True):
            frozen, aligned = _attribute_scores(model, prototypes, vectors[source])
            reps = _text_full_pool_representatives(slate)
            group_ids = experiment.group_for_row[slate.rows[reps]]
            if pid >= 0 and (ids[pid] in ids[slate.rows] or ids[pid] not in {ids[row] for row in blocked}):
                raise ValueError("Source product family became eligible for a search result")
            if not np.array_equal(group_ids[slate.groups], experiment.group_for_row[slate.rows]):
                raise ValueError("Local and catalog candidate groups differ")
            evidence = _pack_scores(experiment.codes[group_ids], frozen, aligned)
            group = slate.groups[compared]
            old_delta = np.zeros(len(prior), dtype=np.float32)
            old_delta[group] = evidence["difference"][group].clip(-4., 4.)
            visible = compared[~np.isin(group, slate.groups[earlier])]
            scale = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** .5
            order, current = _choose_order(slate, earlier, prior, old_delta, visible, scale,
                                                      **{key: value for key, value in ranker.items() if key != "evidence"})
            records.append((slate, reps, compared, order, current, evidence, aligned, vector, blocked))
    return records


def _in_pool_records(records):
    grouped = {key: [] for key in ("all_differences", "new_differences", "trained_labels", "color_pattern")}
    for slate, reps, compared, order, current, evidence, *_ in records:
        group = slate.groups[reps]
        old_groups = slate.groups[compared]
        unseen = ~np.isin(group, old_groups)
        visible = reps[~np.isin(group, slate.groups[order])]
        scale = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, slate.group_sizes)]) ** .5
        unscaled = evidence["difference"].clip(-4., 4.)
        absolute = probability(evidence["absolute"])
        differences = {"all_differences": unscaled, "new_differences": np.where(unseen, unscaled, 0.),
                       "trained_labels": np.log(absolute.clip(1e-8)) - np.log(current.clip(1e-8)),
                       "color_pattern": evidence["color_pattern"].clip(-4., 4.)}
        for name, delta in differences.items():
            grouped[name].append((slate, order, current, delta.astype(np.float32), visible, scale))
    return grouped
