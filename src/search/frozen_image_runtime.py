"""Opt-in staging execution of the frozen image-only ranking pipeline."""

from __future__ import annotations

from src.search import frozen_image_inference as inference

import json
import os
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor, CLIPModel

from src.search import frozen_image_assets as frozen
from src.search.clip_faiss import _feature_tensor
from src.search.clip_pixels import ClipPixels
from src.search import frozen_image_stages as stages
from src.search.frozen_image_assets import checked, np_weights
from src.search.image_texture_features import describe_texture
from src.search.uploads import SearchUploadPhoto


UPLOAD = -1
METHOD = "clip_image_frozen_reference_staging"
RANKING_ABLATIONS = (
    "local_pattern", "siglip_group_edit", "category_gate", "anchored_assignment",
    "catalog_photo_edit", "local_texture_edit", "denim_veto",
)


class FrozenImageRuntime:
    """Load immutable ranker state once and encode the actual uploaded pixels."""

    def __init__(self, engine):
        self.engine = engine
        self.stage_policy = stages.StagePolicy.load()
        assets = self.stage_policy.assets
        self.lock = Lock()
        self.photo = None
        self.timings = {}
        self.work = Counter()
        self.experiment = frozen.FrozenCatalog(assets["catalog"]["model_sha256"])
        if self.experiment.config.artifacts_dir.resolve() != engine.config.artifacts_dir.resolve():
            raise ValueError("The staging encoder and ranking checkpoints require the same catalog")
        self.builder = self.experiment.builder
        self.products = {row["product_id"]: row for row in self.experiment.products}
        self.shared = frozen.FrozenSemanticEvidence(
            self.experiment, assets["caption"]["weights_sha256"], assets["alignment"]["model_sha256"],
            assets["semantic_text_bank_sha256"])
        self.incumbent = assets["incumbent"]
        self.aligned_model = frozen.aligned_model(assets["aligned"]["model_sha256"])

        manifest = inference._read_json(frozen.MANIFEST)
        if frozen.canonical_inputs(manifest["inputs"]) != frozen.fingerprint(
                self.experiment, joint_digest=assets["dual_report_sha256"],
                joint_source_digest=assets["dual_source_sha256"]):
            raise ValueError("Staging checkpoint inputs changed; rebuild the frozen serving checkpoint")
        stored = torch.load(checked(frozen.MODEL, manifest["model_sha256"]), weights_only=True, map_location="cpu")
        counts = stored["counts"]
        dual = inference._CatalogHeads(1024, [len(c) for c in counts]).eval()
        dual.load_state_dict(stored["weights"])
        self.dual = dual, counts
        classifier_path = checked(inference._fashion_clip_attribute_rerank_MODEL, self.stage_policy.fashion_classifier_sha256)
        self.fashion_counts = [torch.tensor(counts) for counts in self.stage_policy.fashion_counts]
        self.classifier = inference._AttributeHeads(512, [len(counts) for counts in self.fashion_counts]).eval()
        self.classifier.load_state_dict(torch.load(classifier_path, weights_only=True, map_location="cpu"))
        utility_path = checked(inference._MODEL_PATH, inference._read_json(inference._FOLDER / "fit.json")["model_sha256"])
        self.utility_checkpoint = torch.load(utility_path, weights_only=True, map_location="cpu")
        color_checkpoint = torch.load(inference._MODEL_CACHE, weights_only=True, map_location="cpu")
        self.color_models = {}
        for key, weights in color_checkpoint["models"].items():
            model = inference._color_model(weights["0.weight"].shape[1], weights["4.weight"].shape[0])
            model.load_state_dict(weights)
            self.color_models[key == "True"] = model.eval()
        self.pattern_settings = frozen.pattern_settings(self.experiment, assets["pattern_settings"])

        training, expanded, mined = (assets[key] for key in ("lora", "expanded", "mined"))
        adapter_paths = (
            checked(inference._fashion_lora_FOLDER / "vision_attention_lora.pt", training["adapter_sha256"]),
            checked(inference._fashion_lora_lists_WEIGHTS.with_stem("vision_attention_lora_lists_expanded"), expanded["adapter_sha256"]),
            checked(inference._rank_failure_mining_FOLDER / "vision_attention_lora_mined.pt", mined["adapter_sha256"]),
        )
        model_dir = inference._MODEL_DIR
        checked(model_dir / "model.safetensors", inference._PIN)
        self.clip = CLIPModel.from_pretrained(model_dir, use_safetensors=True, local_files_only=True,
                                             attn_implementation="eager").requires_grad_(False).eval()
        self.processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.clip_pixels = ClipPixels.from_processor(self.processor)
        self.prefix_backend = training["frozen_prefix_backend"]
        # Cache identities describe the backend that generated the stored features.
        self.inference_prefix_backend = os.environ.get("SEARCH_FROZEN_PREFIX_BACKEND", self.prefix_backend)
        if self.inference_prefix_backend not in {"torch", "openvino"}:
            raise ValueError("SEARCH_FROZEN_PREFIX_BACKEND must be torch or openvino")
        self.prefix = inference._VisionPrefix(self.clip.vision_model).eval()
        self.prefix_requests = {}
        self.shared_fashion_prefix = os.getenv("SEARCH_FROZEN_FASHION_BACKEND", "torch") == "shared_prefix"
        self.request_hidden = None
        self.base_tail = inference._VisionTail(self.clip).eval()
        self.tails = [inference._VisionTail(self.clip).eval() for _ in adapter_paths]
        for tail, path in zip(self.tails, adapter_paths, strict=True):
            inference._load_state(tail, torch.load(path, weights_only=True, map_location="cpu"))
        self.consensus_policy = assets["consensus"]
        self.lora_cache = OrderedDict()
        catalog_hash = inference.file_hash(self.experiment.config.artifacts_dir / "products.jsonl")
        processor_hash = inference.file_hash(model_dir / "preprocessor_config.json")
        self.catalog_lora_signature = {"catalog": catalog_hash, "fashionclip": inference._PIN,
                                       "processor": processor_hash, "backend": self.prefix_backend,
                                       "adapters": [training["adapter_sha256"], expanded["adapter_sha256"],
                                                    mined["adapter_sha256"]], "blend": [.75, .25, .55, .45]}
        self.catalog_lora = {}
        for path in sorted((frozen.FOLDER / "catalog_lora").glob("*.npz")):
            with np.load(path, allow_pickle=False) as saved:
                if json.loads(str(saved["signature"])) != self.catalog_lora_signature:
                    raise ValueError(f"Catalog LoRA embeddings do not match staging weights: {path.name}")
                rows, values = saved["rows"], saved["vectors"]
                if (values.shape != (len(rows), 3, 512) or values.dtype != np.float32
                        or np.any(rows < 0) or np.any(rows >= len(self.builder.ids))):
                    raise ValueError(f"Invalid catalog LoRA embedding shape: {path.name}")
                self.catalog_lora.update(zip(rows, values, strict=True))
        identity = {"revision": inference._MODEL_REVISION, "weights": inference._PIN,
                    "processor": processor_hash, "catalog": catalog_hash}
        self.visual_cache = inference._cached_vectors(identity, self.builder)
        for path in sorted(inference._ROOT.rglob("fashion_vectors.npz")):
            if "independent" in path.parts:
                continue
            with np.load(path, allow_pickle=False) as cache:
                if json.loads(str(cache["fingerprint"])) == identity:
                    self.visual_cache.update(zip(cache["positions"].tolist(), cache["vectors"], strict=True))
        self.hidden_locations = {}
        self.hidden_files = []
        hidden_signature = {"model": inference._PIN, "processor": processor_hash, "catalog": catalog_hash,
                            "backend": self.prefix_backend, "prefix": "fashion-all-except-last-v1"}
        for path in sorted(inference._FOLDER.rglob(f"hidden_{self.prefix_backend}.json")):
            if "independent" in path.parts or not path.with_suffix(".npy").is_file():
                continue
            info = inference._read_json(path)
            if any(info.get(name) != value for name, value in hidden_signature.items()):
                continue
            stored = np.load(path.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
            if len(stored) != len(info["rows"]) or stored.dtype != np.float32:
                raise ValueError(f"Invalid cached FashionCLIP activations: {path.name}")
            self.hidden_files.append(stored)
            self.hidden_locations.update({row: (len(self.hidden_files) - 1, offset) for offset, row in enumerate(info["rows"])})

        self.siglip = inference._FashionEncoder(self.experiment)
        self.upload_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fashion-siglip-upload")
        self.siglip_text = self.siglip.text_bank()
        self.siglip_cache = {}
        self.siglip_identity = self.siglip.signature | {"catalog": catalog_hash}
        candidates = sorted(inference._ROOT.rglob("image_vectors.npz"))
        for path in candidates:
            if "independent" in path.parts:
                continue
            with np.load(path, allow_pickle=False) as cache:
                if json.loads(str(cache["signature"])) == self.siglip_identity:
                    self.siglip_cache.update(zip(cache["rows"].tolist(), cache["vectors"], strict=True))
        for path in sorted((frozen.FOLDER / "catalog_siglip").glob("*.npz")):
            with np.load(path, allow_pickle=False) as cache:
                if json.loads(str(cache["signature"])) != self.siglip_identity:
                    raise ValueError(f"Catalog SigLIP embeddings do not match staging weights: {path.name}")
                rows, vectors = cache["rows"], cache["vectors"]
                if vectors.shape != (len(rows), 768) or np.any(rows < 0) or np.any(rows >= len(self.builder.ids)):
                    raise ValueError(f"Invalid catalog SigLIP embeddings: {path.name}")
                self.siglip_cache.update(zip(rows.tolist(), vectors, strict=True))
        self.group_model, self.exemplars = frozen.group_model(assets["siglip"])
        self.category_report = assets["category"]
        self.category_classifier = frozen.category_model(self.category_report)
        self.pool_report = assets["pool"]
        self.pool_model = frozen.pool_model(self.pool_report)
        self.support_report = assets["support"]
        if self.siglip.signature != self.support_report["fashion_encoder_sha256"]:
            raise ValueError("The staging FashionSigLIP checkpoint differs from the recorded ranker")
        self.support_model = np_weights(checked(inference._pool_photo_support_MODEL, self.support_report["model_sha256"]),
                                        ("center", "scale", "coefficient"))
        self.texture_report, self.denim_report = (assets[key] for key in ("texture", "denim"))
        self.denim_model = np_weights(checked(inference._denim_guard_MODEL, self.denim_report["model_sha256"]),
                                      ("center", "scale", "coefficient"))
        path = checked(inference._local_pattern_match_MODEL, self.texture_report["model_sha256"])
        *texture_model, self.texture_width = np_weights(path, ("center", "scale", "coefficient", "width"))
        self.texture_model = tuple(texture_model)
        with np.load(inference._local_pattern_match_FOLDER / "local_pattern_patches.npz", allow_pickle=False) as cache:
            self.patch_cache = dict(zip(cache["ids"].tolist(), cache["features"], strict=True))
        self.texture_cache = {}
        with np.load(inference._pattern_tail_gain_FOLDER / "texture_vectors.npz", allow_pickle=False) as cache:
            self.texture_cache.update(zip(cache["rows"].tolist(), cache["vectors"], strict=True))
        self.pattern_report = assets["pattern"]
        path = checked(inference._pattern_tail_gain_FOLDER / "pattern_calibration.npz", self.pattern_report["model_sha256"])
        *pattern_model, self.pattern_scale = np_weights(path, ("center", "scale", "coefficients", "texture_scale"))
        self.pattern_model = (self.pattern_report["selected_on_catalog_monitor"], *pattern_model)

    @contextmanager
    def measure(self, key):
        started = perf_counter()
        try:
            yield
        finally:
            self.work[key] += (perf_counter() - started) * 1000

    def open_catalog(self, row):
        pid = self.builder.ids[row]
        with self.measure("catalog_read_decode_ms"), Image.open(self.experiment.config.image_root / pid[:3] / f"{pid}.jpg") as raw:
            self.work["catalog_photo_reads"] += 1
            return raw.convert("RGB")

    def fashion_pixels(self, images):
        if self.clip_pixels is not None and all(image.height not in (1, 3) for image in images):
            return torch.from_numpy(self.clip_pixels(images))
        return self.processor(images=images, return_tensors="pt")["pixel_values"]

    def fashion_vectors(self, images, *, upload=False):
        with self.measure("fashionclip_preprocess_ms"):
            pixels = self.fashion_pixels(images)
        with self.measure("fashionclip_inference_ms"):
            if self.shared_fashion_prefix:
                hidden = self.infer_prefix(pixels)
                if upload:
                    self.request_hidden[UPLOAD] = hidden[0]
                return self.base_tail(torch.from_numpy(hidden)).numpy()
            value = _feature_tensor(self.clip.get_image_features(pixel_values=pixels))
            return normalize(value.float(), dim=1).numpy()

    def visual_features(self, views):
        wanted = {int(row) for fold in views.values() for _, query, _ in fold for row in query.representatives}
        missing_rows = sorted(wanted - self.visual_cache.keys())
        self.work["fashionclip_catalog_cache_misses"] += len(missing_rows)
        for start in range(0, len(missing_rows), 8):
            chunk = missing_rows[start:start+8]
            if self.shared_fashion_prefix:
                hidden = self.hidden_states(chunk)
                with self.measure("fashionclip_inference_ms"):
                    vectors = self.base_tail(torch.from_numpy(hidden)).numpy()
            else:
                with ExitStack() as images:
                    vectors = self.fashion_vectors([images.enter_context(self.open_catalog(row)) for row in chunk])
            self.visual_cache.update(zip(chunk, vectors, strict=True))
        view = (.14, .12, .86, .88)
        box = tuple(round(p * self.photo.size[i % 2]) for i, p in enumerate(view))
        with self.photo.crop(box) as cropped:
            full, crop = self.fashion_vectors([self.photo, cropped], upload=True)
        return {row: self.visual_cache[row] for row in wanted} | {UPLOAD: full}, {UPLOAD: crop}

    def infer_prefix(self, pixels):
        if self.inference_prefix_backend == "torch":
            return self.prefix(pixels).numpy()
        import openvino as ov

        batch = len(pixels) if len(pixels) in (1, 2) else 8
        if batch not in self.prefix_requests:
            if not self.prefix_requests:
                self.prefix_graph = ov.convert_model(self.prefix, example_input=torch.zeros((8, 3, 224, 224)))
                self.prefix_core = ov.Core()
            model = self.prefix_graph.clone()
            model.reshape([batch, 3, 224, 224])
            compiled = self.prefix_core.compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
            if compiled.get_property("INFERENCE_PRECISION_HINT") != ov.Type.f32:
                raise ValueError("Frozen prefix parity requires FP32 inference")
            self.prefix_requests[batch] = compiled.create_infer_request(), compiled.output(0)
        count = len(pixels)
        if count < batch:
            pixels = torch.cat((pixels, pixels[-1:].expand(batch - count, -1, -1, -1)))
        request, output = self.prefix_requests[batch]
        return request.infer([pixels.numpy()], share_outputs=False)[output][:count]

    def hidden_states(self, needed):
        available = self.request_hidden if self.request_hidden is not None else {}
        rows = [int(row) for row in needed if row not in self.hidden_locations and row not in available]
        for start in range(0, len(rows), 8):
            chunk = rows[start:start+8]
            with ExitStack() as images:
                inputs = [self.photo if row == UPLOAD else images.enter_context(self.open_catalog(row)) for row in chunk]
                with self.measure("lora_preprocess_ms"):
                    pixels = self.fashion_pixels(inputs)
            with self.measure("lora_prefix_inference_ms"):
                available.update(zip(chunk, self.infer_prefix(pixels), strict=True))
        states = []
        for row in needed:
            if row in self.hidden_locations:
                file, offset = self.hidden_locations[row]
                state = self.hidden_files[file][offset]
            else:
                state = available[row]
            states.append(state)
        return np.stack(states)

    def encode_lora(self, rows):
        with self.measure("lora_catalog_state_lookup_and_encoding_ms"):
            hidden = self.hidden_states(rows)
        with self.measure("lora_tail_inference_ms"):
            before, adapted, mined = [inference._embeddings(tail, hidden) for tail in self.tails]
            joint = .75 * before + .25 * adapted
            joint /= np.linalg.norm(joint, axis=1, keepdims=True)
            fresh = .55 * joint + .45 * mined
            fresh /= np.linalg.norm(fresh, axis=1, keepdims=True)
        return np.stack((before, joint, fresh), axis=1)

    def lora_vectors(self, needed):
        missing = [int(row) for row in needed if row not in self.lora_cache and row not in self.catalog_lora]
        self.work["lora_catalog_cache_misses"] += sum(row != UPLOAD for row in missing)
        self.work["lora_precomputed_catalog_hits"] += sum(row in self.catalog_lora for row in needed)
        calculated = dict(zip(missing, self.encode_lora(missing), strict=True))
        collected = []
        for row in needed:
            if row == UPLOAD:
                collected.append(calculated[row])
                continue
            if row in self.catalog_lora:
                collected.append(self.catalog_lora[row])
                continue
            if row in calculated:
                self.lora_cache[row] = calculated[row].copy()
            self.lora_cache.move_to_end(row)
            collected.append(self.lora_cache[row])
        while len(self.lora_cache) > 4096:
            self.lora_cache.popitem(last=False)
        return np.stack(collected, axis=1)

    def texture(self):
        return describe_texture(self.photo)

    @staticmethod
    def two_textures(photo):
        box = tuple(round(p * photo.size[i % 2]) for i, p in enumerate((.22, .18, .78, .82)))
        with photo.crop(box) as cropped:
            return np.stack((describe_texture(photo), describe_texture(cropped)))

    def local_rank(self, query):
        descriptors = {}
        if query.clip is not None:
            descriptors[UPLOAD] = self.two_textures(self.photo)
            for row in np.unique(query.texture_targets[query.pattern_only]):
                if row not in self.texture_cache:
                    with self.open_catalog(row) as image:
                        self.texture_cache[row] = self.two_textures(image)
                descriptors[row] = self.texture_cache[row]
        comparisons = inference._prepared_queries([query], descriptors, self.pattern_settings[-1], self.pattern_scale)
        return inference._choose(*comparisons[0], self.pattern_model)

    @staticmethod
    def siglip_pixels(image):
        with image.resize((224, 224), Image.Resampling.BICUBIC) as resized:
            pixels = np.asarray(resized, dtype=np.float32) * (2. / 255.) - 1.
        return np.ascontiguousarray(pixels.transpose(2, 0, 1))

    def encode_siglip(self, pixels):
        embeddings = self.siglip.vision.run(["image_embeds"], {"pixel_values": pixels})[0]
        return self.siglip.normalize(embeddings)

    def upload_siglip(self, photo):
        started = perf_counter()
        with photo:
            pixels = self.siglip_pixels(photo)[None, :]
        prepared = perf_counter()
        picture = self.encode_siglip(pixels)[0]
        finished = perf_counter()
        return picture, (prepared - started) * 1000, (finished - prepared) * 1000

    def siglip_vectors(self, rows):
        pixels = []
        for row in rows:
            with ExitStack() as stack:
                photo = self.photo if row == UPLOAD else stack.enter_context(self.open_catalog(row))
                with self.measure("siglip_preprocess_ms"):
                    pixels.append(self.siglip_pixels(photo))
        with self.measure("siglip_inference_ms"):
            return self.encode_siglip(np.stack(pixels))

    def guarded_rank(self, query, rank, picture, *, skip=""):
        images = {UPLOAD: picture}
        pair = inference._select_pairs(self.experiment, [query], [rank], images, self.siglip_text,
                                   self.exemplars, self.group_model)[0]
        if skip == "siglip_group_edit":
            pair = replace(pair, baseline=-1)
        category_rule = self.category_report["selected"]
        if skip == "category_gate":
            category_rule = category_rule | {"gain_on_catalog_monitor": 0.}
        pool_rule = self.pool_report["policy"]
        if skip == "anchored_assignment":
            pool_rule = pool_rule | {"model": "none"}
        options = inference._import_admission_prepare(self.experiment, [pair], images, self.category_classifier, self.siglip_text[0],
                                    category_rule, self.group_model, self.pool_model, pool_rule)
        panels = list(inference._pool_photo_support_prepare(self.experiment, options, [UPLOAD]))
        wanted = {int(row) for _, gallery in panels[0].galleries for row in gallery}
        new = sorted(wanted - self.siglip_cache.keys())
        self.work["siglip_catalog_cache_misses"] += len(new)
        if new:
            self.siglip_cache.update(zip(new, self.siglip_vectors(new), strict=True))
        images.update({row: self.siglip_cache[row] for row in wanted})
        inference._add_photo_features(panels, images)
        item = inference._actual_row(panels[0], self.support_model, self.support_report["policy"], self.experiment,
                                apply_photo_edit=skip != "catalog_photo_edit")
        if skip == "local_texture_edit":
            return pair, item["ranked"]
        needed = inference._photo_ids([item])
        descriptors = {}
        for pid in needed:
            if pid == item["source"]:
                descriptors[pid] = inference._patches(self.photo)
                continue
            if pid not in self.patch_cache:
                with self.open_catalog(self.builder.positions[pid]) as photo:
                    self.patch_cache[pid] = inference._patches(photo)
            descriptors[pid] = self.patch_cache[pid]
        ranks = inference._baseline_rank(item, descriptors, self.texture_width, self.texture_model, self.texture_report,
                                      self.denim_report, self.denim_model, picture, self.products,
                                      apply_denim_veto=skip != "denim_veto")
        return pair, ranks

    @torch.inference_mode()
    def search(self, image, top_k, *, trace_candidates=False, ablations=(), excluded_product_ids=()):
        if any(stage not in RANKING_ABLATIONS for stage in ablations):
            raise ValueError("Unknown ranking ablation")
        excluded_rows = frozenset(self.builder.positions[pid] for pid in excluded_product_ids)
        started = perf_counter()
        with self.lock, ExitStack() as stack:
            self.work.clear()
            photo = image.pixels if isinstance(image, SearchUploadPhoto) else image
            if not isinstance(photo, Image.Image):
                photo = stack.enter_context(Image.open(photo))
            if photo.mode != "RGB":
                photo = stack.enter_context(photo.convert("RGB"))
            self.photo = photo
            self.request_hidden = {}
            siglip_upload = None
            copy = None
            try:
                copy = photo.copy()
                siglip_upload = self.upload_pool.submit(self.upload_siglip, copy)
                vector = self.engine.encoder.encode_images([image if isinstance(image, SearchUploadPhoto) else photo])[0]
                color = inference.describe_color(photo)
                encoded = perf_counter()
                request = inference._Request("uploaded-image", UPLOAD, "", vector, color, excluded_rows, set())
                early = stages.early_rank(self, request)
                first = perf_counter()
                row, embeddings = stages.late_rank(self, request, early)
                second = perf_counter()
                query = inference._original_queries(self.experiment, self.shared, [(row, request)],
                                                 self.incumbent, embeddings, self.aligned_model)[0]
                rank = self.local_rank(query)
                with self.measure("siglip_upload_wait_ms"):
                    picture, preprocess_ms, inference_ms = siglip_upload.result()
                self.work["siglip_upload_preprocess_ms"] = preprocess_ms
                self.work["siglip_upload_inference_ms"] = inference_ms
                pair, ranked = self.guarded_rank(query, rank, picture)
                slate = pair.row
                third = perf_counter()
                values = dict(zip(slate.ids, slate.cosine, strict=True))
                scores = [float(values[pid]) for pid in ranked]
                if top_k > len(ranked):
                    tail_scores, tail = self.engine.image_color_ranking.search(self.engine.index, vector[None, :], color,
                                                                              top_k + len(ranked), excluded_rows)
                    seen = set(ranked)
                    for candidate, score in zip(tail[0], tail_scores[0], strict=True):
                        if candidate < 0:
                            continue
                        pid = str(self.builder.ids[candidate])
                        if pid not in seen:
                            ranked.append(pid)
                            scores.append(float(score))
                            seen.add(pid)
                self.timings = {name: round((end - begin) * 1000, 3) for name, begin, end in (
                    ("clip_and_color_ms", started, encoded), ("fashionclip_ranking_ms", encoded, first),
                    ("lora_and_caption_ms", first, second), ("siglip_and_texture_ms", second, third))}
                detail = {key: round(value, 3) if key.endswith("_ms") else value for key, value in self.work.items()}
                if trace_candidates:
                    detail["candidate_pool"] = {
                        "product_ids": slate.ids.tolist(), "groups": slate.groups.tolist(),
                        "cosine": slate.cosine.tolist(), "group_sizes": slate.group_sizes.tolist(),
                        "log_group_prior": pair.case.prior.tolist(),
                    }
                if ablations:
                    variants = {}
                    for stage in ablations:
                        candidate, alternative = self.guarded_rank(
                            query, -1 if stage == "local_pattern" else rank, picture, skip=stage)
                        if not np.array_equal(candidate.row.ids, slate.ids):
                            raise ValueError(f"Ablation changed the fixed candidate pool: {stage}")
                        variants[stage] = list(alternative[:top_k])
                    detail["ranking_ablations"] = variants
                return list(zip(ranked[:top_k], np.minimum.accumulate(scores)[:top_k], strict=True)), self.timings, detail
            finally:
                if copy is not None and (siglip_upload is None or siglip_upload.cancel()):
                    copy.close()
                self.photo = None
                self.request_hidden = None
