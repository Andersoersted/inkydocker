"""Pinned ONNX photo taggers. AI dependencies remain optional."""

from __future__ import annotations

import hashlib
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image, ImageOps

from backend.services.photo_prompts import OBJECTS, SCENES

_RAM = {
    "pretrained": "CannotFindObject/RAM_ONNX",
    "revision": "6c4ca81fb841e359c043c1e8f92f62bf5c3b8c18",
}
MODELS = {
    "small": {
        "model_name": "SigLIP 2 Base · INT8",
        "description": "Fast CPU tagging for common subjects and scenes",
        "pretrained": "onnx-community/siglip2-base-patch16-256-ONNX",
        "revision": "d1114256522a37ffa257a0a58017348ab0058db2",
    },
    "medium": {
        "model_name": "Recognize Anything (RAM)",
        "description": "Recommended for everyday photos with multiple subjects",
        **_RAM,
    },
    "large": {
        "model_name": "RAM++",
        "description": "Detailed tagging for larger servers",
        **_RAM,
    },
}

# Only these files may be downloaded. Keep labels and thresholds paired with
# the exact ONNX export. Both RAM variants share these two files on disk.
_LABEL_FILES = {
    "ram_tag_list.txt": (41904, "5d96d2f7225527480ad773aaac76b6e5c08a18adf6eae9ca7d2ab923d5e7bd8b"),
    "ram_tag_list_threshold.txt": (22016, "b6f81d0de1bc7f9c251af512c413eae976c77dbfbadf700d4e3d90510f4c6447"),
}
FILES = {
    "small": {
        "tokenizer.json": (34363039, "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"),
        "onnx/text_model_int8.onnx": (283438275, "6f59b39d880c413042314b79302b74d0dd93b273caf8fbfdb1eb2df61a7fefd4"),
        "onnx/vision_model_int8.onnx": (94737653, "8243a496e524bf8fa19830ff42a40a4bae2e97acc2e288d4ae97601edf954977"),
    },
    "medium": {
        **_LABEL_FILES,
        "ram.onnx": (901453704, "0037868bff30109e881cd4a87f8f9ee70a410e776557c75175e5b3f4e26f2ad3"),
    },
    "large": {
        **_LABEL_FILES,
        "ram_plus.onnx": (1859243322, "4197a2cd19b6623e1286e9feda991e793fed7749ed9cee9793b174fee0eb844f"),
    },
}


def is_ai_available() -> bool:
    return all(find_spec(name) is not None for name in ("onnxruntime", "numpy", "tokenizers"))


def model_bytes(model_id: str) -> int:
    return sum(size for size, _ in FILES[model_id].values())


def list_models() -> list[dict]:
    return [{"id": key, **info, "download_bytes": model_bytes(key)} for key, info in MODELS.items()]


def _verified(path: Path, size: int, checksum: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == checksum


def model_folder(model_id, cache_dir):
    return Path(cache_dir) / MODELS[model_id]["revision"]


def prepare_model(model_id, cache_dir, use_gpu, report):
    """Report progress and stop if superseded. Only expose complete verified files."""
    info = MODELS[model_id]
    folder = model_folder(model_id, cache_dir)
    total = model_bytes(model_id)
    done = 0
    for name, (size, checksum) in FILES[model_id].items():
        path = folder / name
        if not report("checking", done / total):
            return None
        if _verified(path, size, checksum):
            done += size
            continue

        url = f"https://huggingface.co/{info['pretrained']}/resolve/{info['revision']}/{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        if not report("downloading", done / total):
            return None
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
                response.raise_for_status()
                with part.open("wb") as stream:
                    for chunk in response.iter_bytes(1024 * 1024):
                        stream.write(chunk)
                        if stream.tell() > size:
                            raise ValueError(f"Unexpected size for {name}")
                        if not report("downloading", (done + stream.tell()) / total):
                            return None
            if not _verified(part, size, checksum):
                raise ValueError(f"Download verification failed for {name}")
            part.replace(path)
        except httpx.HTTPError as exc:
            # Redirect targets may include signed query strings.
            raise RuntimeError(f"Could not download {name} from Hugging Face. Check connectivity.") from exc
        finally:
            part.unlink(missing_ok=True)
        done += size

    if not report("loading", 1.0):
        return None
    if model_id == "small":
        model = SiglipTagger(folder, use_gpu)
    else:
        model = RamTagger(folder, model_id, use_gpu)
    # Verify the full inference path before declaring the model ready.
    with BytesIO() as probe:
        Image.new("RGB", (64, 64), "skyblue").save(probe, format="PNG")
        probe.seek(0)
        model.scores(probe)
    return model


def _session(path, use_gpu):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    # Return large temporary tensors between photos on memory-limited hubs.
    options.enable_cpu_mem_arena = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    providers = ["CPUExecutionProvider"]
    if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
        ort.preload_dlls(directory="")
        providers.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(str(path), options, providers=providers)


def _pixels(image_path, size, mean, std):
    import numpy as np

    with Image.open(image_path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255
    pixels = (pixels - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


class RamTagger:
    """RAM and RAM++ predict individual logits over 4,585 English tags."""

    # Generic verbs and media terms tend to crowd out searchable subjects.
    _SKIP = {"image", "picture", "photo", "sit", "stand", "lay", "pose", "wear", "hold", "take"}

    def __init__(self, folder, model_id, use_gpu):
        import numpy as np

        self.labels = (folder / "ram_tag_list.txt").read_text(encoding="utf-8").splitlines()
        self.thresholds = np.loadtxt(folder / "ram_tag_list_threshold.txt")
        self.session = _session(folder / ("ram.onnx" if model_id == "medium" else "ram_plus.onnx"), use_gpu)
        if len(self.labels) != len(self.thresholds) or self.session.get_outputs()[0].shape[-1] != len(self.labels):
            raise ValueError("RAM label data does not match the model")

    def scores(self, image_path):
        import numpy as np

        pixels = _pixels(image_path, 384, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        logits = self.session.run(None, {self.session.get_inputs()[0].name: pixels})[0][0]
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        # Each tag has its own published cutoff. Express strength as the
        # fraction of the remaining range above it. Cutoff 1 disables a tag.
        return {
            self.labels[i]: float((probabilities[i] - self.thresholds[i]) / (1 - self.thresholds[i]))
            for i in np.flatnonzero(probabilities > self.thresholds)
            if self.labels[i] not in self._SKIP
        }


class SiglipTagger:
    """Encode the compact vocabulary once, then release the text encoder."""

    def __init__(self, folder, use_gpu):
        import numpy as np
        from tokenizers import Tokenizer

        prompts = []
        self.labels = []
        for label, plural in OBJECTS.items():
            article = "an" if label[0] in "aeiou" else "a"
            prompts.extend([f"{article} {label}", plural])
            self.labels.extend([label, label])
        prompts.extend(SCENES.values())
        self.labels.extend(SCENES)

        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tokenizer.enable_padding(length=64)
        tokens = tokenizer.encode_batch([f"this is a photo of {p}." for p in prompts])
        ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
        encoder = _session(folder / "onnx/text_model_int8.onnx", use_gpu)
        vectors = np.concatenate([
            encoder.run(["pooler_output"], {"input_ids": batch})[0]
            for batch in np.array_split(ids, (len(ids) + 15) // 16)
        ])
        self.text = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).T
        del encoder
        self.session = _session(folder / "onnx/vision_model_int8.onnx", use_gpu)

    def scores(self, image_path):
        import numpy as np

        pixels = _pixels(image_path, 256, 0.5, 0.5)
        vector = self.session.run(["pooler_output"], {"pixel_values": pixels})[0]
        similarities = (vector / np.linalg.norm(vector)) @ self.text
        # Scale and bias from google/siglip2-base-patch16-256. Short phrases
        # score below full captions, so shift the match slider by 4 log odds.
        logits = similarities * 112.90118 - 16.771803
        strengths = 1 / (1 + np.exp(-np.clip(logits + 4.0, -80, 80)))
        scores = {}
        for label, strength in zip(self.labels, strengths[0]):
            scores[label] = max(float(strength), scores.get(label, 0.0))
        return scores
