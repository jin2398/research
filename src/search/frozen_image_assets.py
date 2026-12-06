"""Load the signed checkpoints required by the frozen serving configuration."""

from __future__ import annotations

from src.search import frozen_image_inference as inference

from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from torch import nn

from src.search.image_texture_ranking import PatternEvidence
from src.search.review_dataset import file_hash


FOLDER = inference._ROOT / "serving"
MODEL = FOLDER / "dual_attribute_heads.pt"
MANIFEST = FOLDER / "dual_attribute_heads.json"
JOINT_SOURCE = Path("scripts/experiment_image_joint_visual_attributes.py")
JOINT_REPORT = Path("docs/search_image_joint_visual_attributes_20261130.json")


def checked(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f"Frozen ranking artifact does not match its reference: {path.name}")
    return path


def np_weights(path, names):
    with np.load(path, allow_pickle=False) as saved:
        return tuple(saved[name] for name in names)


def canonical_inputs(inputs):
    files = {}
    module = JOINT_SOURCE.name
    for name, digest in inputs.items():
        path = Path(name.replace("\\", "/"))
        absolute = path.is_absolute() or PureWindowsPath(name).is_absolute()
        if absolute and path.parent.name == "scripts" and path.name == module:
            path = Path("scripts") / module
        key = path.as_posix()
        if key in files:
            raise ValueError(f"Ambiguous classifier input path: {key}")
        files[key] = digest
    return files


def fingerprint(experiment, *, joint_digest, joint_source_digest):
    artifacts = experiment.config.artifacts_dir
    files = (artifacts / "products.jsonl", artifacts / "products.index",
             inference._CACHE, inference._EMBEDDINGS)
    inputs = {str(path): file_hash(path) for path in files}
    inputs[str(JOINT_REPORT)] = joint_digest
    inputs[str(JOINT_SOURCE)] = joint_source_digest
    return canonical_inputs(inputs)


class FrozenCatalog(inference._Experiment):
    def __init__(self, digest):
        self.config = inference.SearchConfig.from_yaml(inference._CONFIG_PATH)
        self.products, self.families, ranker = inference._load_baseline(self.config)
        self.builder = inference._CandidateLists(self.config, (self.products, self.families, ranker))
        self.codes = self.builder.original.catalog.group_codes
        self.group_for_row = self.builder.original.group_for_row
        saved = torch.load(checked(inference._CATALOG_MODEL, digest), map_location="cpu", weights_only=True)
        self.counts = saved["counts"]
        self.catalog = inference._CatalogHeads(
            self.builder.index.d, [len(counts) for counts in self.counts]).eval()
        self.catalog.load_state_dict(saved["weights"])


class FrozenSemanticEvidence(inference._SharedEvidence):
    def __init__(self, experiment, caption_digest, alignment_digest, text_bank_digest):
        caption = checked(inference._WEIGHTS, caption_digest)
        alignment = checked(inference._text_attribute_alignment_WEIGHTS, alignment_digest)
        saved = torch.load(caption, weights_only=True, map_location="cpu")
        self.center, self.spread = saved["center"].numpy(), saved["scale"].numpy()
        self.head = nn.Sequential(nn.Linear(len(self.center), 32), nn.LayerNorm(32), nn.GELU(),
                                  nn.Dropout(.16), nn.Linear(32, 1)).eval()
        self.head.load_state_dict(saved["weights"])
        self.alignment = inference._TextAlignment(512).eval()
        self.alignment.load_state_dict(torch.load(alignment, weights_only=True, map_location="cpu"))
        path = checked(inference._aligned_tail_gain_FOLDER / "semantic_text_bank.npz", text_bank_digest)
        with np.load(path, allow_pickle=False) as bank:
            self.prototypes = [torch.from_numpy(bank[f"attr_{field}"]) for field in range(3)]
            self.words = bank["words"]
        self.experiment = experiment


def aligned_model(digest):
    path = checked(inference._aligned_tail_gain_FOLDER / "model.pt", digest)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = inference._network(len(saved["mean"])).eval()
    model.load_state_dict(saved["weights"])
    return model, saved["mean"].numpy(), saved["scale"].numpy(), saved["policy"]


def pattern_settings(experiment, settings):
    directory = experiment.config.artifacts_dir
    texture = PatternEvidence.load(directory.parent / "image_texture_classifier_v10.npz", directory,
                                   experiment.products)
    return None, *settings, texture


def group_model(settings):
    path = checked(inference._fashionsiglip_rank_FOLDER / "fashion_siglip_exemplars.npz", settings["model_sha256"])
    with np.load(path, allow_pickle=False) as saved:
        model = settings["policy"], saved["center"], saved["scale"], saved["coefficient"], []
        exemplar = inference._ExemplarBank(saved["exemplar_rows"], saved["exemplar_vectors"], saved["exemplar_codes"])
    return model, exemplar


def category_model(settings):
    path = checked(inference._category_gate_FOLDER / "classifier.npz", settings["model_sha256"])
    weights = np_weights(path, ("center", "bias", "coefficient", "counts"))
    return *weights, int(weights[-1].sum())


def pool_model(settings):
    return np_weights(checked(inference._MODEL, settings["model_sha256"]), ("center", "scale", "coefficient"))
