"""
Automatic image tagging with OpenCLIP (zero-shot classification).

Runs only inside the Celery worker; torch is imported lazily so the web
server never loads the (large) model into memory.
"""
import gc
import logging
import sys

from services.imaging import open_image

log = logging.getLogger(__name__)

# quick_gelu must match how the weights were trained, otherwise accuracy silently drops.
MODELS = {
    "small": {"arch": "ViT-B-32", "pretrained": "laion400m_e32", "quick_gelu": True,
              "label": "Small – fastest (~600 MB)"},
    "medium": {"arch": "ViT-L-14", "pretrained": "openai", "quick_gelu": True,
               "label": "Medium – balanced (~1.7 GB)"},
    "large": {"arch": "ViT-H-14", "pretrained": "laion2b_s32b_b79k", "quick_gelu": False,
              "label": "Large – most accurate (~4 GB)"},
}
DEFAULT_MODEL = "small"

LABELS = sorted(set("""
person people man woman child baby group-of-people crowd portrait selfie face
car truck bus train vehicle bicycle motorcycle airplane boat
building house church castle bridge tower skyscraper interior furniture chair table sofa bed
computer laptop phone television book clock bottle cup plate food fruit vegetable meal cake drink
animal dog cat bird fish horse cow sheep wildlife pet insect
tree flower plant grass mountain hill river lake ocean sea beach forest desert snow ice waterfall
sky cloud sun moon stars rain fog rainbow
city street road park garden farm countryside village harbor office kitchen bedroom living-room
sports concert party wedding holiday christmas travel
day night sunrise sunset autumn winter spring summer
landscape cityscape seascape aerial-view close-up macro
painting drawing illustration cartoon poster text document map chart screenshot
colorful black-and-white monochrome vintage minimal abstract
""".split()))
LABELS = [label.replace("-", " ") for label in LABELS]

_state = {"key": None, "model": None, "preprocess": None, "text": None, "device": None}


def _load(model_size):
    """Load (or reuse) the CLIP model and pre-computed label embeddings."""
    import open_clip
    import torch

    model_size = model_size if model_size in MODELS else DEFAULT_MODEL
    if _state["key"] == model_size:
        return _state

    # Free the previous model before loading another one.
    _state.update(key=None, model=None, preprocess=None, text=None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    spec = MODELS[model_size]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.warning("Loading tagging model %s (%s)", model_size, spec["arch"])
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 20000))  # some checkpoints need a deep stack to load
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            spec["arch"], pretrained=spec["pretrained"], device=device, force_quick_gelu=spec["quick_gelu"])
    finally:
        sys.setrecursionlimit(old_limit)
    model.eval()

    tokenizer = open_clip.get_tokenizer(spec["arch"])
    with torch.no_grad():
        text = model.encode_text(tokenizer([f"a photo of {label}" for label in LABELS]).to(device))
        text = text / text.norm(dim=-1, keepdim=True)

    _state.update(key=model_size, model=model, preprocess=preprocess, text=text, device=device)
    return _state


def score_image(path, model_size):
    """Return [(label, confidence), ...] sorted best first. Confidences sum to 1."""
    import torch

    state = _load(model_size)
    image = open_image(path).convert("RGB")
    pixels = state["preprocess"](image).unsqueeze(0).to(state["device"])
    with torch.no_grad():
        features = state["model"].encode_image(pixels)
        features = features / features.norm(dim=-1, keepdim=True)
        probs = (100.0 * features @ state["text"].T).softmax(dim=-1)[0].cpu().tolist()
    return sorted(zip(LABELS, probs), key=lambda item: item[1], reverse=True)


def pick_tags(scores, max_tags, min_confidence):
    """Choose tags above the confidence threshold; always keep at least the best one."""
    tags = [label for label, p in scores if p >= min_confidence][:max(1, max_tags)]
    if not tags and scores:
        tags = [scores[0][0]]
    return tags
