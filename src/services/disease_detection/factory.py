from dataclasses import replace

from PIL import Image

from src.core.config import settings
from src.core.logging import get_logger
from src.services.disease_detection.interface import DetectionResult
from src.services.disease_detection.providers.gemini import GeminiProvider
from src.services.disease_detection.providers.kindwise import KindwiseProvider
from src.services.disease_detection.providers.yolo import YoloProvider

logger = get_logger(__name__)

_yolo: YoloProvider | None = None
_kindwise: KindwiseProvider | None = None
_gemini: GeminiProvider | None = None


def startup() -> None:
    """Build the providers once, at app startup.

    Only the local model is required. Each remote provider is built when its
    credential is present and skipped otherwise, so a missing optional key
    degrades the chain instead of stopping the app booting.
    """
    global _yolo, _kindwise, _gemini
    _yolo = YoloProvider()

    if settings.KINDWISE_API_KEY:
        _kindwise = KindwiseProvider()
        logger.info("kindwise fallback enabled (%s)", settings.KINDWISE_API_URL)
    else:
        logger.warning("KINDWISE_API_KEY not set - kindwise fallback disabled")

    if settings.GEMINI_API_KEY:
        _gemini = GeminiProvider()
        logger.info("gemini fallback enabled (%s)", settings.GEMINI_MODEL)
    else:
        logger.warning("GEMINI_API_KEY not set - gemini fallback disabled")


async def shutdown() -> None:
    global _kindwise, _gemini
    if _kindwise is not None:
        await _kindwise.aclose()
        _kindwise = None
    if _gemini is not None:
        await _gemini.aclose()
        _gemini = None


def enabled_providers() -> list[str]:
    """The providers that will be tried, in chain order."""
    return [p.name for p in (_yolo, _kindwise, _gemini) if p is not None]


def _confident(result: DetectionResult | None, threshold: float) -> bool:
    """True when a provider produced an answer we trust at `threshold`."""
    return (
        result is not None
        and result.confidence is not None
        and result.confidence >= threshold
    )


async def _with_message(result: DetectionResult) -> DetectionResult:
    """Attach Gemini's Arabic advice to an answer that came from Kindwise.

    Kindwise names diseases from its own open taxonomy, so its answers cannot be
    looked up in the local advice sheet the way the local model's fixed classes
    are -- Gemini writes the text instead.

    A missing message is never worth a missing verdict: if Gemini is disabled or
    the call fails, the Kindwise answer is returned unchanged with message None.
    """
    if result.disease is None or _gemini is None:
        return result
    message = await _gemini.describe(result.disease)
    return replace(result, message=message)


def _describe(result: DetectionResult | None) -> str:
    if result is None:
        return "no answer"
    label = result.disease or ("healthy" if result.is_healthy else "none")
    return f"{label} {result.confidence:.2f}" if result.confidence is not None else label


def _has_verdict(result: DetectionResult | None) -> bool:
    """True when a provider named a disease or called the plant healthy."""
    return result is not None and (result.disease is not None or result.is_healthy is not None)


async def detect_disease(
    image: Image.Image, raw: bytes, content_type: str
) -> DetectionResult | None:
    """Ask each provider in turn, stopping at the first answer we trust.

    When a later provider gives no answer (quota, outage), fall back to the
    latest low-confidence verdict we already have rather than returning nothing.
    """
    result = await _yolo.detect(image, raw, content_type)
    if _confident(result, settings.YOLO_DISEASE_CONF):
        return result
    fallback = result if _has_verdict(result) else None
    previous = "yolo"

    if _kindwise is not None:
        logger.info("escalating to kindwise (%s=%s)", previous, _describe(result))
        result = await _kindwise.detect(image, raw, content_type)
        # "not a plant" is a definitive verdict rather than a weak one, so it
        # ends the chain instead of buying a third opinion on a photo of a bicycle.
        if result is not None and not result.is_plant:
            return result
        if _confident(result, settings.KINDWISE_CONF):
            return await _with_message(result)
        if _has_verdict(result):
            fallback = await _with_message(result)
        previous = "kindwise"

    if _gemini is not None:
        logger.info("escalating to gemini (%s=%s)", previous, _describe(result))
        result = await _gemini.detect(image, raw, content_type)
        if result is not None:
            return result

    if fallback is not None:
        logger.warning("escalation gave no answer, serving low-confidence fallback (%s)", _describe(fallback))
    return fallback
