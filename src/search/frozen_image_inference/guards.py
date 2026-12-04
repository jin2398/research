"""Apply final category, texture and catalog evidence to conservative rank edits."""

from __future__ import annotations

from PIL import Image
from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.special import softmax
from src.search.image_texture_features import describe_texture
import numpy as np
import torch

from . import constants as _stage_constants
from . import ranking as _stage_ranking
from . import semantics as _stage_semantics
from . import vision as _stage_vision


def _actual_row(panel, model, policy, experiment, *, apply_photo_edit=True):
    entry = panel.options
    row = entry.row
    chosen = _select(panel, model, policy) if apply_photo_edit else -1
    order = _order_after(entry, chosen)
    ids = experiment.builder.ids
    positions = experiment.builder.positions
    codes = experiment.builder.original.catalog.codes
    source = str(ids[panel.source]) if panel.source >= 0 else "uploaded-image"
    output = {"source": source, "ranked": row.ids[order].tolist(), "relevant": sorted(row.relevant),
              "prior_changed": chosen >= 0, "actions": []}
    if chosen >= 0 or not len(entry.slots):
        return output
    old = row.ids[order[entry.slots]]
    new = row.ids[entry.products]
    old_code = codes[[positions[pid] for pid in old]]
    new_code = codes[[positions[pid] for pid in new]]
    changed = old_code != new_code
    expected = _group_scores(panel, model, policy)
    group_margin = _stage_constants._DISCOUNT[entry.slots] * (expected[panel.donor] - expected[panel.outgoing])
    photo_margin = panel.photo_features[panel.donor, 2] - panel.photo_features[panel.outgoing, 2]
    for i in np.flatnonzero(changed.sum(axis=1) == 1):
        output["actions"].append({"slot": int(entry.slots[i]), "donor": str(new[i]), "outgoing": str(old[i]),
                                  "field": _stage_constants._FIELDS[int(changed[i].argmax())], "gain": float(entry.gain[i]),
                                  "first_loss": bool(entry.first_loss[i]), "group_margin": float(group_margin[i]),
                                  "photo_margin": float(photo_margin[i]), "original_margin": float(entry.expected[i])})
    return output


@dataclass
class _Pool:
    ids: np.ndarray
    relevant: set
    order: np.ndarray
    groups: np.ndarray
    first: np.ndarray
    slots: np.ndarray
    items: np.ndarray
    original_columns: np.ndarray
    outside: np.ndarray
    allowed: np.ndarray
    local_groups: np.ndarray
    ideal: np.ndarray
    features: np.ndarray
    priors: np.ndarray
    cosine: np.ndarray
    hits: np.ndarray


def _anchored_pool_prepare(experiment, rows, pictures, classifier, text_bank, incumbent, reference_model):
    prepared = []
    for entry in _category_gate_prepare(experiment, rows, pictures, classifier, text_bank):
        pair = entry.original
        selected = _decision(entry, incumbent)
        case, ranked = pair.case, pair.case.order.copy()
        if selected >= 0:
            ranked[case.positions[selected]] = case.products[selected]
        groups = pair.row.groups
        first = _stage_semantics._cached_finish_first_positions(groups[ranked], len(pair.row.group_sizes))
        slots = np.flatnonzero(first[groups[ranked]] < np.arange(len(ranked)))
        if len(slots):
            pinned = np.setdiff1d(ranked, ranked[slots])
            items = np.flatnonzero((first[groups] < slots[-1]) & ~np.isin(np.arange(len(groups)), pinned))
        else:
            items = np.empty(0, dtype=np.int64)
        present, local = np.unique(groups[items], return_inverse=True)
        original = np.searchsorted(items, ranked[slots])
        outside = ~np.isin(items, ranked)
        allowed = slots[:, None] > first[groups[items]][None, :]
        features = case.features[present].copy()
        features[:, 7] = _stage_constants._DISCOUNT[first[present]]
        features[:, 8] = np.bincount(groups[ranked], minlength=len(first))[present] / len(ranked)
        # Use the previous calibrated logits on the exact replay as an offset for the new fit.
        _, center, scale, coefficient, _ = reference_model
        prior = case.prior[present] + ((features - center) / scale) @ coefficient
        item_cosine = pair.row.cosine[items]
        max_cosine = np.full(len(present), -1.)
        np.maximum.at(max_cosine, local, item_cosine)
        prepared.append(_Pool(pair.row.ids, pair.row.match, ranked, groups, first, slots, items, original, outside,
                             allowed, local, np.maximum(1., _stage_constants._IDEAL[np.minimum(10, case.sizes[present])]),
                             features, prior, item_cosine - max_cosine[local],
                             np.isin(pair.row.ids[items], list(pair.row.match))))
    return prepared


def _assign(row, utility, *, required_hit_slot=None):
    if not len(row.slots):
        return row.order
    allowed = row.allowed
    if required_hit_slot is not None:
        allowed = allowed.copy()
        allowed[required_hit_slot] &= row.hits
    positions = np.arange(len(row.slots))
    forbidden = -2. * len(positions) * (np.abs(utility).max() + 1.)
    _, columns = linear_sum_assignment(np.where(allowed, utility, forbidden), maximize=True)
    before = utility[positions, row.original_columns].sum()
    if not allowed[positions, columns].all() or utility[positions, columns].sum() <= before + 1e-12:
        return row.order
    order = row.order.copy()
    order[row.slots] = row.items[columns]
    after_first = _stage_semantics._cached_finish_first_positions(row.groups[order], len(row.first))
    if len(set(order)) != len(order) or not np.array_equal(after_first, row.first):
        raise ValueError("Pool assignment changed an anchor or duplicated an item")
    return order


def _anchored_pool_rank(row, model, rule):
    if not len(row.slots) or rule["model"] == "none":
        return row.order
    center, scale, coefficient = model
    logits = row.priors.copy()
    if rule["model"] == "pool_fit":
        logits += ((row.features - center) / scale) @ coefficient
    expected = (softmax(logits) / row.ideal)[row.local_groups] + .035 * row.cosine
    # Import a genuinely better candidate while avoiding small changes in near-tied slots.
    changed = row.items[None, :] != row.order[row.slots, None]
    utilities = _stage_constants._DISCOUNT[row.slots, None] * expected[None, :]
    utilities -= .002 * changed + rule["external_cost"] * row.outside[None, :]
    return _assign(row, utilities)


def _inspect(row):
    signals = np.stack([row.probability, row.caption_probability, row.joint_probability, row.attribute_probability])
    average = signals.mean(axis=0)
    group = int(average.argmax())
    present = row.groups[row.current] == group
    if not present.any():
        return None
    size = np.maximum(1., _stage_constants._IDEAL[np.minimum(10, row.group_sizes)])
    evidence = float(average[group])
    agreement = int(np.count_nonzero(signals.argmax(axis=1) == group))
    alternatives = []
    original = _stage_constants._DISCOUNT[:len(present)] @ present
    baseline = _stage_semantics._forecast(row, row.current, average, size)
    for result, _, delay in _stage_semantics._choices(row):
        relevant_at = row.groups[result] == group
        improvement = (_stage_constants._DISCOUNT[:len(result)] @ relevant_at - original) / size[group]
        if improvement > 0:
            change = _stage_semantics._forecast(row, result, average, size) - baseline
            alternatives.append((result, improvement, change, delay))
    return evidence, agreement, alternatives


@dataclass
class _Pair:
    source: int
    row: _stage_semantics._Candidates
    case: _stage_ranking._Case
    baseline: int
    choices: np.ndarray
    expected: np.ndarray
    outgoing: np.ndarray
    incoming: np.ndarray


@dataclass
class _Options:
    original: _Pair
    candidates: np.ndarray
    differences: np.ndarray


def _category_gate_prepare(experiment, rows, image, model, text_bank):
    category_codes = experiment.builder.original.catalog.codes
    positions = experiment.builder.positions
    center, bias, coefficient, counts, _ = model
    output = []
    for pair in rows:
        case = pair.case
        out = pair.row.ids[case.order[case.positions]]
        incoming = pair.row.ids[case.products]
        old = category_codes[np.asarray([positions[pid] for pid in out], dtype=np.int64)]
        new = category_codes[np.asarray([positions[pid] for pid in incoming], dtype=np.int64)]
        matching = old == new
        fits = ~matching[:, 0] & matching[:, 1] & matching[:, 2]
        if pair.baseline >= 0 and not fits[pair.baseline]:
            fits[:] = False
        options = np.flatnonzero(fits)
        picture = image[pair.source]
        learned = (picture - center) @ coefficient * np.sqrt(picture.size) + bias
        gone, added = old[options, 0], new[options, 0]
        trained_categories = (counts[gone] >= 4) & (counts[added] >= 4)
        category_margin = np.tanh(3. * (learned[added] - learned[gone]))
        text = text_bank @ picture
        text_margin = np.tanh((text[added] - text[gone]) / .07)
        direction = np.where(trained_categories, .75 * category_margin + .25 * text_margin, text_margin)
        output.append(_Options(pair, options, direction))
    return output


def _decision(entry, settings):
    old = entry.original.baseline
    if not len(entry.candidates) or settings.get("gain_on_catalog_monitor", 1.) <= 0:
        return old
    if settings["method"] == "veto":
        if old < 0:
            return old
        position = int(np.searchsorted(entry.candidates, old))
        return -1 if entry.differences[position] < -settings["margin"] else old
    pair = entry.original
    scores = pair.expected[entry.candidates].copy()
    scores += settings["strength"] * entry.differences * _stage_constants._DISCOUNT[pair.case.positions[entry.candidates]]
    option = int(scores.argmax())
    return int(entry.candidates[option]) if scores[option] > settings["margin"] else -1


def _select_pairs(experiment, queries, reference_choices, images, priors, exemplar, group_model):
    output = []
    positions = experiment.builder.positions
    for query, choice in zip(queries, reference_choices, strict=True):
        score, prior = _stage_vision._evidence_for(experiment, query.row, images[query.source], priors,
                                          exemplar=exemplar, source=query.source)
        row, case = _prepare(query, choice, score, added_prior=prior, consider_existing=True)
        selected = _choose_edits(case, group_model)
        baseline = selected[0] if selected else -1
        estimated = _stage_ranking._expected(case, *group_model[1:4])
        possible = np.argsort(-estimated, kind="stable")[:2]
        possible = possible[estimated[possible] >= -.01]
        outgoing = row.ids[case.order[case.positions[possible]]]
        incoming = row.ids[case.products[possible]]
        output.append(_Pair(query.source, row, case, baseline, possible, estimated,
                           np.array([positions[pid] for pid in outgoing], dtype=np.int64),
                           np.array([positions[pid] for pid in incoming], dtype=np.int64)))
    return output


def _foreground_box(image):
    with image.resize((80, 80), Image.Resampling.BILINEAR) as sample:
        rgb = np.asarray(sample, dtype=np.float32) / 255.
    edge = np.concatenate((rgb[:5].reshape(-1, 3), rgb[-5:].reshape(-1, 3),
                           rgb[:, :5].reshape(-1, 3), rgb[:, -5:].reshape(-1, 3)))
    background = np.median(edge, axis=0)
    background_distance = np.max(np.abs(edge - background), axis=1)
    difference = np.max(np.abs(rgb - background), axis=2)
    threshold = max(.10, float(np.quantile(background_distance, .72)) + .045)
    visible = np.argwhere(difference > threshold)
    if not .035 * 6400 <= len(visible) <= .82 * 6400:
        return (0, 0, image.width, image.height)
    low = np.clip((np.quantile(visible, .02, axis=0) - 5.5) / 80, 0., 1.)
    high = np.clip((np.quantile(visible, .98, axis=0) + 6.5) / 80, 0., 1.)
    if np.any(high - low < .25):
        return (0, 0, image.width, image.height)
    return (int(low[1] * image.width), int(low[0] * image.height),
            min(image.width, max(1, int(np.ceil(high[1] * image.width)))),
            min(image.height, max(1, int(np.ceil(high[0] * image.height)))))


@dataclass
class _import_admission_Options:
    row: _Pool
    order: np.ndarray
    slots: np.ndarray
    products: np.ndarray
    features: np.ndarray
    gain: np.ndarray
    first_loss: np.ndarray
    expected: np.ndarray
    consensus: np.ndarray
    weight: np.ndarray


def _options(row, order):
    available = np.flatnonzero(~np.isin(row.items, order))
    # Pick one outside visual representative per already displayed group.
    best_first = available[np.argsort(-row.cosine[available], kind="stable")]
    _, first = np.unique(row.local_groups[best_first], return_index=True)
    choices = best_first[first]
    from_items = np.searchsorted(row.items, order[row.slots])
    eligible = row.allowed[:, choices] & (row.local_groups[from_items, None] != row.local_groups[choices])
    idx, choice_positions = np.nonzero(eligible)
    slots, adding, removing = row.slots[idx], choices[choice_positions], from_items[idx]
    if not len(slots):
        empty = np.empty(0)
        return _import_admission_Options(row, order, slots, row.items[adding], np.empty((0, 0)), empty, empty.astype(bool), empty, empty, empty)

    donor, old = row.local_groups[adding], row.local_groups[removing]
    features = row.features
    visual_model = softmax(features[:, 12])
    votes = softmax(features[:, :4], axis=0)
    primary = softmax(row.priors)
    normalized = np.column_stack((votes, visual_model, primary)) / row.ideal[:, None]
    difference = normalized[donor] - normalized[old]
    consensus = (difference > 0.).mean(axis=1)
    discount = _stage_constants._DISCOUNT[slots]
    expected = discount * (.55 * difference[:, -1] + .45 * np.median(difference[:, :-1], axis=1))
    # Relative relevance, evidence agreement, group placement, and photo distance.
    matrix = np.column_stack((normalized[donor], normalized[old], difference, consensus,
                              features[donor, 5] - features[old, 5], row.cosine[adding] - row.cosine[removing],
                              features[donor, 7:9], features[old, 7:9], discount))
    hit_before, hit_after = row.hits[removing], row.hits[adding]
    actual_idcg = max(1., _stage_constants._IDEAL[min(10, len(row.relevant))])
    gain = discount * (hit_after.astype(np.int8) - hit_before.astype(np.int8)) / actual_idcg
    first_before = _stage_ranking._first_hit(row, order)
    first_loss = (slots == first_before) & hit_before & ~hit_after
    weight = discount / np.sqrt(row.ideal[donor] * row.ideal[old])
    return _import_admission_Options(row, order, slots, row.items[adding], matrix, gain, first_loss, expected, consensus, weight)


def _probabilities(row, model):
    if not len(row.slots):
        return np.empty((0, 2))
    center, scale, coefficient = model
    return expit(np.column_stack((np.ones(len(row.slots)), (row.features - center) / scale)) @ coefficient)


def _order_after(row, choice):
    if choice < 0:
        return row.order
    order = row.order.copy()
    order[row.slots[choice]] = row.products[choice]
    if len(set(order)) != len(order) or not np.array_equal(
            _stage_semantics._cached_finish_first_positions(row.row.groups[order], len(row.row.first)), row.row.first):
        raise ValueError("The import changed an anchor or repeated an item")
    return order


def _import_admission_prepare(experiment, rows, pictures, classifier, text_bank, category_rule, reference_model, pool_model, pool_rule):
    pools = _anchored_pool_prepare(experiment, rows, pictures, classifier, text_bank, category_rule, reference_model)
    return [_options(row, _anchored_pool_rank(row, pool_model, pool_rule)) for row in pools]


@dataclass
class _Cases:
    ranked: list[str]
    relevant: set[str]
    slots: np.ndarray
    products: list[str]
    features: np.ndarray
    gain: np.ndarray
    first_loss: np.ndarray
    weight: np.ndarray
    patch_margin: np.ndarray
    baseline_margin: np.ndarray


def _patches(image):
    bounds = _foreground_box(image)
    with image.crop(bounds) as garment:
        result = []
        for view in _stage_constants._VIEW:
            box = (int(view[0] * garment.width), int(view[1] * garment.height),
                   max(1, int(np.ceil(view[2] * garment.width))), max(1, int(np.ceil(view[3] * garment.height))))
            with garment.crop(box) as section:
                result.append(describe_texture(section))
    return np.stack(result)


def _actions_for(row):
    return [edit for edit in row["actions"] if edit["field"] == "pattern"]


def _photo_ids(rows):
    wanted = set()
    for row in rows:
        edits = _actions_for(row)
        if edits:
            wanted.add(row["source"])
            wanted.update(edit[field] for edit in edits for field in ("donor", "outgoing"))
    return wanted


def _distance(source, candidates, scale):
    differences = np.abs(source[None, :, None, :] - candidates[:, None, :, :]) / scale
    pairwise = np.log1p(differences).mean(axis=-1)
    query_best = pairwise.min(axis=2)
    other_best = pairwise.min(axis=1)
    local = .5 * (np.median(query_best, axis=1) + np.median(other_best, axis=1))
    aligned = pairwise.diagonal(axis1=1, axis2=2).mean(axis=1)
    return np.column_stack((local, aligned))


def _local_pattern_match_prepare(row, visuals, width):
    edits = _actions_for(row)
    slots = np.asarray([edit["slot"] for edit in edits], dtype=np.int64)
    positions = [edit["donor"] for edit in edits]
    matrix, patch, priors, weights = np.empty((0, 0)), np.empty(0), np.empty(0), np.empty(0)
    if edits:
        source = visuals[row["source"]]
        removed = np.stack([visuals[edit["outgoing"]] for edit in edits])
        added = np.stack([visuals[edit["donor"]] for edit in edits])
        old, new = _distance(source, removed, width), _distance(source, added, width)
        patch = old[:, 0] - new[:, 0]
        weight = _stage_constants._DISCOUNT[slots]
        reference = np.asarray([[edit[key] for key in ("group_margin", "photo_margin", "original_margin")] for edit in edits])
        priors = .60 * reference[:, 0] + .40 * reference[:, 2]
        matrix = np.column_stack((reference, old, new, old - new, weight))
        weights = weight
    return _Cases(row["ranked"], set(row["relevant"]), slots, positions, matrix,
                 np.asarray([edit["gain"] for edit in edits]), np.asarray([edit["first_loss"] for edit in edits]),
                 weights, patch, priors)


def _pick(row, probabilities, rule):
    if not len(row.slots) or rule["method"] == "none":
        return -1
    if rule["method"] == "texture":
        score = row.baseline_margin + .12 * np.tanh(row.patch_margin) * row.weight
    else:
        score = (probabilities[:, 0] - 1.35 * probabilities[:, 1]) * row.weight
    active = np.flatnonzero((row.patch_margin > rule["photo_margin"]) & (score > rule["score_margin"]))
    return int(active[np.argmax(score[active])]) if len(active) else -1


def _baseline_rank(item, patches, width, model, texture, current, classifier, image, products, *, apply_denim_veto=True):
    row = _local_pattern_match_prepare(item, patches, width)
    choice = _pick(row, _probabilities(row, model), texture["policy"])
    if choice < 0:
        return row.ranked
    position = int(row.slots[choice])
    old, new = row.ranked[position], row.products[choice]
    old_pattern, new_pattern = products[old]["pattern"], products[new]["pattern"]
    if apply_denim_veto and {old_pattern, new_pattern} == _stage_constants._denim_guard_PATTERNS:
        probability = _stage_vision._predict(classifier, image)
        supported = probability if new_pattern == "Denim" else 1. - probability
        if supported < current["policy"]["min_confidence"]:
            return row.ranked
    ranked = row.ranked.copy()
    ranked[position] = new
    return ranked


@dataclass
class _pattern_tail_gain_Query:
    row: _stage_semantics._Candidates
    source: int
    order: np.ndarray
    positions: np.ndarray
    products: np.ndarray
    scores: np.ndarray
    gains: np.ndarray
    pattern_only: np.ndarray
    old: int
    clip: np.ndarray | None
    texture_targets: np.ndarray


def _original_queries(experiment, shared, pairs, incumbent, photos, model):
    groups = experiment.builder.original.catalog.codes
    results = []
    scorer, mean, scale, policy = model
    for row, request in pairs:
        if request.relevant != row.match:
            raise ValueError("The candidate cache refers to a different query")
        order = _stage_ranking._incumbent(row, incumbent["policy"])
        rows = np.asarray([experiment.builder.positions[pid] for pid in row.ids])
        slate, catalog_groups = experiment.slate(request.key, request.vector, request.color,
                                                    request.blocked, request.relevant)
        candidates = _stage_semantics._aligned_tail_gain_actions_for(experiment, shared, rows, row.cosine, order, (slate.v9, catalog_groups),
                                         request.vector, photos[request.source], np.isin(row.ids, list(row.match)),
                                         len(row.match), allow_unseen=False)
        outgoing = rows[order[candidates.positions]]
        incoming = rows[candidates.products]
        old_codes, new_codes = groups[outgoing], groups[incoming]
        eligible = np.all(old_codes[:, :2] == new_codes[:, :2], axis=1) & (old_codes[:, 2] != new_codes[:, 2])
        old = -1
        with torch.inference_mode():
            scores = scorer(torch.from_numpy((candidates.features - mean) / scale)).flatten().numpy() / 10.
        if len(scores) and scores.max() > policy["threshold"] and policy["gain_per_actionable_list"] > 0:
            old = int(np.argmax(scores))
        useful = eligible.any() and (old < 0 or eligible[old])
        targets = np.column_stack((outgoing, incoming))
        results.append(_pattern_tail_gain_Query(row, request.source, order, candidates.positions, candidates.products, scores,
                             candidates.gains, eligible, old, request.vector if useful else None, targets))
    return results


def _features_for(query, texture, classifier, scale):
    selection = np.flatnonzero(query.pattern_only)
    pairs = query.texture_targets[selection]
    source = texture[query.source]
    before = np.stack([texture[row] for row in pairs[:, 0]])
    after = np.stack([texture[row] for row in pairs[:, 1]])
    prior, full = classifier.predict(query.clip, source[0])
    old_pattern, new_pattern = classifier.codes[pairs].T
    clip_gap = np.log(prior[new_pattern].clip(.002)) - np.log(prior[old_pattern].clip(.002))
    pattern_gap = np.log(full[new_pattern].clip(.002)) - np.log(full[old_pattern].clip(.002))
    old_distance = np.abs(before - source) / scale
    new_distance = np.abs(after - source) / scale
    distance_gain = np.log1p(old_distance).mean(axis=2) - np.log1p(new_distance).mean(axis=2)
    relative = query.row.cosine[query.products[selection]] - query.row.cosine[query.order[query.positions[selection]]]
    features = np.column_stack((query.scores[selection], clip_gap, pattern_gap, pattern_gap - clip_gap,
                                distance_gain, relative, _stage_constants._DISCOUNT[query.positions[selection]]))
    return selection, features


def _prepared_queries(queries, texture, classifier, scale):
    return [(query, *_features_for(query, texture, classifier, scale)) if query.clip is not None
            else (query, np.empty(0, dtype=np.int64), np.empty((0, 8))) for query in queries]


def _choose(query, options, features, model):
    policy, center, scale, coefficient = model
    if not len(options):
        return query.old
    if policy["method"] == "texture_veto":
        # The frozen texture classifier must favor the incoming pattern over
        # the outgoing one. Reapply the original action score after that test.
        scores = np.where(features[:, 2] > 0., query.scores[options], -np.inf)
    else:
        terms = np.c_[np.ones(len(options)), (features - center) / scale]
        scores = query.scores[options] + policy["strength"] * (terms @ coefficient)
    chosen = int(scores.argmax())
    return int(options[chosen]) if scores[chosen] > policy["margin"] else -1


@dataclass
class _Panel:
    options: _import_admission_Options
    source: int
    galleries: list[tuple[int, np.ndarray]]
    donor: np.ndarray
    outgoing: np.ndarray
    photo_features: np.ndarray | None = None


def _gallery_for(experiment, candidate_rows, source):
    family = experiment.families
    by_id = experiment.builder.ids
    seen = {family[by_id[source]]} if source >= 0 else set()
    representatives = []
    for row in candidate_rows:
        key = family[by_id[row]]
        if key in seen:
            continue
        representatives.append(row)
        seen.add(key)
        if len(representatives) == 3:
            break
    if not representatives:
        raise ValueError("A displayed group has no photo outside the query family")
    return np.asarray(representatives, dtype=np.int64)


def _pool_photo_support_prepare(experiment, rows, sources):
    positions = experiment.builder.positions
    for entry, source in zip(rows, sources, strict=True):
        slate = entry.row
        if not len(entry.slots):
            yield _Panel(entry, source, [], np.empty(0, dtype=int), np.empty(0, dtype=int))
            continue
        incoming = np.searchsorted(slate.items, entry.products)
        outgoing = np.searchsorted(slate.items, entry.order[entry.slots])
        donor, old = slate.local_groups[incoming], slate.local_groups[outgoing]
        global_groups = np.unique(slate.groups[slate.items])
        groups = np.unique(np.r_[donor, old])
        galleries = []
        for group in groups:
            eligible = np.flatnonzero(slate.local_groups == group)
            ranked = eligible[np.argsort(-slate.cosine[eligible], kind="stable")]
            anchor = entry.order[slate.first[global_groups[group]]]
            chosen = [positions[slate.ids[row]] for row in np.r_[anchor, slate.items[ranked]]]
            galleries.append((int(group), _gallery_for(experiment, chosen, source)))
        yield _Panel(entry, source, galleries, donor, old)


def _add_photo_features(panels, pictures):
    for panel in panels:
        count = len(panel.options.row.priors)
        if not panel.galleries:
            continue
        features = np.zeros((count, 5))
        query = pictures[panel.source]
        for group, representatives in panel.galleries:
            vectors = np.stack([pictures[pid] for pid in representatives])
            similarity = vectors @ query
            anchor = similarity[0]
            strongest = np.sort(similarity)[-min(2, len(similarity)):]
            features[group] = (anchor, strongest[-1], strongest.mean(), np.median(similarity), np.ptp(similarity))
        # Fit only the comparison groups for which the exact same visual statistics exist.
        panel.photo_features = features


def _group_scores(panel, model, rule):
    row = panel.options.row
    features = panel.photo_features
    included = np.asarray([group for group, _ in panel.galleries])
    center, scale, coefficient = model
    if rule["kind"] == "calibrated":
        photo_logits = ((features[included] - center) / scale) @ coefficient
    else:
        photo_logits = features[included, 2] / .075
    posterior = softmax(row.priors[included] + rule["strength"] * photo_logits) / row.ideal[included]
    scores = np.zeros(len(row.priors))
    scores[included] = posterior
    return scores


def _select(panel, model, rule):
    if not panel.galleries or rule["kind"] == "none":
        return -1
    features = panel.photo_features
    scores = _group_scores(panel, model, rule)
    expected = _stage_constants._DISCOUNT[panel.options.slots] * (scores[panel.donor] - scores[panel.outgoing])
    visual_advantage = features[panel.donor, 2] - features[panel.outgoing, 2]
    permitted = np.flatnonzero((visual_advantage > rule["photo_margin"]) & (expected > rule["gain_margin"]))
    return int(permitted[np.argmax(expected[permitted])]) if len(permitted) else -1


def _prepare(query, chosen, optical_features=None, *, added_prior=None, consider_existing=False):
    row = query.row
    order = query.order.copy()
    if chosen >= 0:
        order[query.positions[chosen]] = query.products[chosen]
    ranked = row.groups[order]
    group_count = len(row.group_sizes)
    first = _stage_semantics._cached_finish_first_positions(ranked, group_count)
    repeats = np.flatnonzero(first[ranked] < np.arange(len(order)))
    group_presence = first < len(order)
    # Use the full evidence so rare groups outside the old result are visible.
    probabilities = np.column_stack((row.probability, row.caption_probability, row.joint_probability,
                                     row.attribute_probability))
    logs = np.log(probabilities.clip(1e-6))
    mean = probabilities.mean(axis=1)
    best_cosine = np.full(group_count, -1.)
    np.maximum.at(best_cosine, row.groups, row.cosine)
    frequency = np.bincount(ranked, minlength=group_count)
    features = np.column_stack((
        logs, np.ptp(logs, axis=1), best_cosine, np.log1p(row.group_sizes),
        np.where(group_presence, _stage_constants._DISCOUNT[first.clip(0, 9)], 0.),
        frequency / len(order),
    ))
    if optical_features is not None:
        features = np.column_stack((features, optical_features))
    # Keep several credible absent groups as options without selecting on labels.
    missing = np.flatnonzero(~group_presence)
    options = missing[np.argsort(-mean[missing], kind="stable")[:5]]
    # A second route can surface a close visual match with weaker model votes.
    visual = missing[np.argsort(-best_cosine[missing], kind="stable")[:2]]
    options = np.union1d(options, visual)
    if added_prior is not None:
        extra = missing[np.argsort(-added_prior[missing], kind="stable")[:4]]
        options = np.union1d(options, extra)
        mean = .6 * mean + .4 * added_prior
    candidates = []
    for group in options:
        product = np.flatnonzero(row.groups == group)
        if len(product):
            candidates.append(product[np.argmax(row.cosine[product])])
    positions = np.repeat(repeats, len(candidates))
    products = np.tile(np.asarray(candidates, dtype=np.int64), len(repeats))
    if consider_existing:
        existing_positions, existing_products = _stage_ranking._proposals(row.groups, row.cosine, order)
        positions = np.r_[positions, existing_positions]
        products = np.r_[products, existing_products]
    related = np.isin(row.ids, list(row.match))
    true_groups = np.unique(row.groups[related])
    if len(true_groups) > 1:
        raise ValueError("Strict benchmark relevance crossed multiple groups")
    truth = int(true_groups[0]) if len(true_groups) else None
    gains = (related[products].astype(np.int8) - related[order[positions]].astype(np.int8))
    gains = gains * _stage_constants._DISCOUNT[positions] / max(1., _stage_constants._IDEAL[min(len(row.match), 10)])
    case = _stage_ranking._Case(order, row.groups, row.group_sizes, positions, products, features,
                            np.log(mean.clip(1e-8)), truth, gains)
    return row, case


def _choose_edits(case, model):
    policy, center, width, coefficient, _ = model
    if not len(case.positions) or policy["gain_on_catalog_monitor"] <= 0.:
        return []
    gains = _stage_ranking._expected(case, center, width, coefficient)
    slots, products, chosen = set(), set(), []
    count = policy.get("max_edits", 1)
    for index in np.argsort(-gains, kind="stable"):
        if gains[index] <= policy["threshold"]:
            break
        slot, product = case.positions[index], case.products[index]
        if slot in slots or product in products:
            continue
        slots.add(slot)
        products.add(product)
        chosen.append(int(index))
        if len(chosen) == count:
            break
    return chosen
