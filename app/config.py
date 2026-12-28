"""Settings. Everything comes from environment variables (or a .env file); nothing secret lives in the repo."""
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Load ENV_FILE (if set) and then ./.env. Values already in the environment win."""
    for p in (os.getenv("ENV_FILE"), ROOT / ".env"):
        if p and Path(p).is_file():
            load_dotenv(p, override=False)


@dataclass
class Settings:
    model: str = "gpt-6.2-astra"
    base_url: str = ""
    api_key: str = ""
    data_dir: Path = ROOT / "data"
    max_upload_mb: int = 100
    price_in_per_m: float = 8.0       # USD per million input tokens  (default prices; override with PRICE_IN_PER_M)
    price_out_per_m: float = 40.0     # USD per million output tokens
    ocr_engine: str = "none"          # which layout / OCR engine reads scanned PDFs: "cu" (Azure Content Understanding) or "none"
    ocr_mode: str = "auto"            # off = never, auto = only PDFs with scanned pages, always = every PDF

    @classmethod
    def from_env(cls) -> "Settings":
        load_env()
        base = os.getenv("AZURE_OPENAI_BASE_URL", "")
        if not base and os.getenv("AZURE_DECISIONS_LUNA_CHAT_ENDPOINT"):          # same variables as the notebooks
            u = urlparse(os.environ["AZURE_DECISIONS_LUNA_CHAT_ENDPOINT"])
            base = f"{u.scheme}://{u.netloc}/openai/v1"
        return cls(
            model=os.getenv("MODEL_NAME", cls.model),
            base_url=base,
            api_key=os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("AZURE_DECISIONS_LUNA_KEY", ""),
            data_dir=Path(os.getenv("DATA_DIR", str(ROOT / "data"))),
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "100")),
            price_in_per_m=float(os.getenv("PRICE_IN_PER_M", "8.0")),
            price_out_per_m=float(os.getenv("PRICE_OUT_PER_M", "40.0")),
            ocr_engine=os.getenv("OCR_ENGINE", "cu"),            # "cu" only does something when AZURE_CU_ENDPOINT and AZURE_CU_KEY are set
            ocr_mode=os.getenv("OCR_MODE", "auto").strip().lower(),
        )

    def make_engine(self):
        """The OCR / layout engine, or None when it is switched off or not configured (the local parsers are used then)."""
        from .engines import build_engine
        if self.ocr_mode not in ("off", "auto", "always"):
            raise ValueError(f"OCR_MODE must be off, auto or always (got {self.ocr_mode!r})")
        return build_engine(self.ocr_engine)

    def make_llm(self):
        """The chat model: ChatOpenAI on the Responses API, pointed at the Azure deployment (as in the notebook)."""
        if not (self.base_url and self.api_key):
            raise RuntimeError("Model is not configured. Set AZURE_DECISIONS_LUNA_CHAT_ENDPOINT and AZURE_DECISIONS_LUNA_KEY "
                               "(or AZURE_OPENAI_BASE_URL and AZURE_OPENAI_API_KEY) in .env. See .env.example.")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=self.model, base_url=self.base_url, api_key=self.api_key, use_responses_api=True)

    def cost(self, in_tokens: int, out_tokens: int) -> float:
        return round(in_tokens / 1e6 * self.price_in_per_m + out_tokens / 1e6 * self.price_out_per_m, 4)
