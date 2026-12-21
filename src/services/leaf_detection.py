import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)

# Zero-shot leaf gate: the image is compared against these captions and the
# probability mass on LEAF_PROMPTS is the leaf score. The other captions give
# common look-alikes (green clothes, furniture, people, vegetables) somewhere
# better to land than "leaf".
LEAF_PROMPTS = [
    "a close-up photo of a plant leaf",
    "a photo of a single leaf on a plain background",
    "a photo of plant leaves with disease spots",
    "a photo of a crop plant's leaves",
]
OTHER_PROMPTS = [
    "a photo of a person",
    "a portrait of a face",
    "a photo of an animal",
    "a photo of a green object",
    "a photo of green clothes",
    "a photo of furniture",
    "a photo of a vehicle",
    "a photo of a building",
    "a photo of a lawn or grass field",
    "an aerial photo of farmland",
    "a photo of vegetables or fruit",
    "a painting or drawing",
    "a screenshot or text",
    "a photo of a green wall",
]

_model = None
_processor = None
_text_features: torch.Tensor | None = None


def _normalized(features) -> torch.Tensor:
    # transformers 5 returns a model output object; older versions a tensor.
    features = getattr(features, "pooler_output", features)
    return features / features.norm(dim=-1, keepdim=True)


def load_model() -> None:
    global _model, _processor, _text_features
    _processor = AutoProcessor.from_pretrained(settings.LEAF_MODEL_ID)
    _model = AutoModel.from_pretrained(settings.LEAF_MODEL_ID, dtype=torch.float16)
    _model.to(settings.LEAF_DEVICE).eval()
    with torch.no_grad():
        text = _processor(
            text=LEAF_PROMPTS + OTHER_PROMPTS,
            padding="max_length",
            max_length=64,
            return_tensors="pt",
        ).to(settings.LEAF_DEVICE)
        _text_features = _normalized(_model.get_text_features(**text))
    logger.info("leaf model %s loaded on %s", settings.LEAF_MODEL_ID, settings.LEAF_DEVICE)


def has_leaf(image: Image.Image) -> bool:
    """True if the image's leaf score is at least LEAF_THRESHOLD."""
    pixels = _processor(images=image, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        image_features = _normalized(
            _model.get_image_features(pixel_values=pixels.to(settings.LEAF_DEVICE, torch.float16))
        )
        probs = (100 * image_features @ _text_features.T).float().softmax(dim=-1)[0]
    score = float(probs[: len(LEAF_PROMPTS)].sum())
    logger.info("leaf detection: score=%.3f threshold=%.2f", score, settings.LEAF_THRESHOLD)
    return score >= settings.LEAF_THRESHOLD
