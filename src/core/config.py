from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Zero-shot leaf gate (SigLIP 2). Leaf scores sit near 1.0 and look-alikes
    # near 0, so the threshold is not sensitive anywhere in 0.4-0.9.
    LEAF_MODEL_ID: str = "google/siglip2-so400m-patch14-384"
    LEAF_THRESHOLD: float = 0.5
    # Separate from DEVICE: this ~1B-param model belongs on the GPU even when
    # the YOLO disease model runs on CPU.
    LEAF_DEVICE: str = "cuda:0"
    DISEASE_MODEL_PATH: str = str(ROOT / "PlantDiseaseDetection.pt")
    # Acceptance threshold applied in Python, not YOLO's own conf floor. Below
    # this the local answer is not trusted and Kindwise is asked instead.
    YOLO_DISEASE_CONF: float = 0.35
    DEVICE: str = "cuda:0"
    IMAGE_SIZE: int = 640
    KINDWISE_API_URL: str = "https://crop.kindwise.com/api/v1"
    KINDWISE_API_KEY: str = ""
    KINDWISE_TIMEOUT: float = 20.0
    # Below this probability the fallback is unsure too and Gemini is asked.
    KINDWISE_CONF: float = 0.50

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash-lite"
    # In milliseconds, unlike KINDWISE_TIMEOUT above: the Gemini SDK takes an
    # int of milliseconds and divides it by 1000 internally.
    GEMINI_TIMEOUT_MS: int = 20000


settings = Settings()
