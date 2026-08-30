"""LMM detector using local LLaVA for multi-view hallucination checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import json
import re
import sys

import numpy as np
from PIL import Image


@dataclass
class LmmDetection:
    global_bias: float
    view_scores: Dict[str, float]
    notes: List[str]


def _view_query(view_name: str) -> str:
    """The one question both backends ask about a rendered view."""
    return (
        "You are checking a render of a 3D mesh for geometric hallucinations: "
        "duplicated features (Janus faces/limbs), floating disconnected "
        "fragments, holes or tunnels that should not exist, and incoherent or "
        "impossible geometry. "
        f"The view name is '{view_name}'. "
        "Respond with ONLY a JSON object with keys: severity (0-1 float, 0 = "
        "clean, 1 = severely hallucinated), notes (short string)."
    )


class LLaVADetector:
    def __init__(
        self,
        model_path: str,
        model_base: Optional[str] = None,
        device: str = "auto",
        max_new_tokens: int = 256,
    ) -> None:
        llava_root = Path(__file__).resolve().parents[1] / "LLaVA"
        if llava_root.exists():
            sys.path.insert(0, str(llava_root))

        import torch
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.torch = torch
        self.image_dtype = torch.float16 if device == "cuda" else torch.float32

        model_name = get_model_name_from_path(model_path)
        tokenizer, model, image_processor, _ = load_pretrained_model(
            model_path=model_path,
            model_base=model_base,
            model_name=model_name,
            device=device,
        )
        self.tokenizer = tokenizer
        self.model = model
        self.image_processor = image_processor
        self.model_name = model_name

    def score_view(self, view_name: str, image_path: Path) -> tuple[float, str]:
        from llava.constants import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_START_TOKEN,
            DEFAULT_IM_END_TOKEN,
            IMAGE_TOKEN_INDEX,
            IMAGE_PLACEHOLDER,
        )
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        image = Image.open(image_path).convert("RGB")
        query = _view_query(view_name)

        image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        if IMAGE_PLACEHOLDER in query:
            if self.model.config.mm_use_im_start_end:
                query = re.sub(IMAGE_PLACEHOLDER, image_token_se, query)
            else:
                query = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, query)
        else:
            if self.model.config.mm_use_im_start_end:
                query = image_token_se + "\n" + query
            else:
                query = DEFAULT_IMAGE_TOKEN + "\n" + query

        conv_mode = _resolve_conv_mode(self.model_name)
        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        images_tensor = process_images(
            [image],
            self.image_processor,
            self.model.config,
        ).to(self.model.device, dtype=self.image_dtype)

        input_ids = tokenizer_image_token(
            prompt,
            self.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        ).unsqueeze(0).to(self.model.device)

        with self.torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=images_tensor,
                image_sizes=[image.size],
                do_sample=False,
                temperature=0.0,
                top_p=None,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
            )

        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        severity, notes = _parse_detection(outputs)
        return severity, notes


class LlavaGgufDetector:
    """LLaVA-v1.6 via a quantized GGUF checkpoint (llama.cpp) — the backend
    that actually fits this machine.

    The HF :class:`LLaVADetector` needs the full fp16 7B weights (~15 GB),
    which neither the 4 GB GPU nor 16 GB RAM can host. A Q4_K_M GGUF is
    ~4.1 GB and runs CPU-only through ``llama-cpp-python``, so the proposal's
    "local LLaVA-v1.6 deployment" is satisfied without new hardware. Same
    ``score_view`` contract, so ``detect_issues`` / ``VlmDetector`` work with
    either backend unchanged.

    ``mmproj_path`` (the CLIP vision projector, a separate ~600 MB GGUF) is
    auto-discovered next to the model file when not given.
    """

    def __init__(
        self,
        model_path: str,
        mmproj_path: Optional[str] = None,
        n_ctx: int = 4096,          # LLaVA-1.6 image embeddings alone can be ~2.9k tokens
        n_threads: Optional[int] = None,
        max_new_tokens: int = 256,
    ) -> None:
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import Llava16ChatHandler

        model = Path(model_path)
        if mmproj_path is None:
            candidates = sorted(model.parent.glob("*mmproj*.gguf"))
            if not candidates:
                raise FileNotFoundError(
                    f"No mmproj*.gguf vision projector found beside {model} — "
                    "pass mmproj_path / --llava-mmproj-path explicitly"
                )
            mmproj_path = str(candidates[0])

        self.max_new_tokens = max_new_tokens
        self.model_name = model.stem
        self.llm = Llama(
            model_path=str(model),
            chat_handler=Llava16ChatHandler(clip_model_path=str(mmproj_path), verbose=False),
            n_ctx=n_ctx,
            n_threads=n_threads,
            verbose=False,
        )

    def score_view(self, view_name: str, image_path: Path) -> tuple[float, str]:
        import base64

        raw = Path(image_path).read_bytes()
        suffix = Path(image_path).suffix.lower().lstrip(".") or "png"
        uri = f"data:image/{'jpeg' if suffix in ('jpg', 'jpeg') else suffix};base64," \
              f"{base64.b64encode(raw).decode()}"

        out = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                        {"type": "text", "text": _view_query(view_name)},
                    ],
                },
            ],
            max_tokens=self.max_new_tokens,
            temperature=0.0,
        )
        text = (out["choices"][0]["message"]["content"] or "").strip()
        return _parse_detection(text)


def create_detector(
    model_path: str,
    model_base: Optional[str] = None,
    max_new_tokens: int = 256,
    mmproj_path: Optional[str] = None,
    max_api_calls: int = 200,
):
    """Pick the detector backend from the ``model_path`` string:

    * ``claude*`` (e.g. ``claude-opus-5``) → the Anthropic API backend
      (:mod:`lmm_detector_api`). Optional, billed per call, and **not** covered
      by a Claude Pro subscription — see that module's docstring.
    * ``*.gguf`` → quantized llama.cpp (CPU-friendly), the local default.
    * anything else → the original HF LLaVA-repo loader.
    """
    if str(model_path).lower().startswith("claude"):
        from lmm_detector_api import ClaudeVlmDetector

        return ClaudeVlmDetector(
            model=str(model_path),
            max_calls=max_api_calls,
            max_new_tokens=max(max_new_tokens, 512),
        )
    if str(model_path).lower().endswith(".gguf"):
        return LlavaGgufDetector(
            model_path=model_path,
            mmproj_path=mmproj_path,
            max_new_tokens=max_new_tokens,
        )
    return LLaVADetector(
        model_path=model_path,
        model_base=model_base,
        max_new_tokens=max_new_tokens,
    )


def detect_issues(
    view_paths: Dict[str, Path],
    detector: Optional[LLaVADetector] = None,
) -> LmmDetection:
    if not view_paths:
        return LmmDetection(global_bias=0.0, view_scores={}, notes=["no_views"])
    if detector is None:
        raise RuntimeError("LLaVA detector not configured")

    view_scores: Dict[str, float] = {}
    notes: List[str] = []
    for name, path in view_paths.items():
        severity, note = detector.score_view(name, path)
        view_scores[name] = severity
        if note:
            notes.append(f"{name}:{note}")

    global_bias = float(np.mean(list(view_scores.values()))) if view_scores else 0.0
    return LmmDetection(global_bias=global_bias, view_scores=view_scores, notes=notes)


def _parse_detection(text: str) -> tuple[float, str]:
    """Extract a (severity, notes) pair from the model's reply.

    LLaVA is asked for a strict ``{"severity": .., "notes": ".."}`` JSON object,
    but a quantized 7B model frequently ignores that and answers in prose. Three
    fallbacks, in order, so a non-JSON reply is never silently read as 0.0
    ("clean") — which would bias the detector toward missing hallucinations, the
    opposite of what a detector should do:

    1. a JSON object with a numeric ``severity``;
    2. a bare ``severity = 0.3`` / ``severity: 0.3`` mention in prose;
    3. a qualitative-word map ("clean"→0.05 … "severe"→0.9), so descriptive
       answers still yield a graded severity instead of a parse failure.
    """
    # 1. strict JSON
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if "severity" in data:
                severity = float(data.get("severity", 0.0))
                notes = str(data.get("notes", "")) or text.strip()
                return float(max(0.0, min(1.0, severity))), notes
        except Exception:
            pass

    # 2. a numeric severity mentioned in prose
    num = re.search(r"severity[^0-9]{0,12}(\d*\.?\d+)", text, re.IGNORECASE)
    if num:
        try:
            severity = float(num.group(1))
            if severity > 1.0:  # e.g. "8/10" or a stray percentage
                severity = severity / 10.0 if severity <= 10.0 else severity / 100.0
            return float(max(0.0, min(1.0, severity))), text.strip()
        except Exception:
            pass

    # 3. qualitative-word fallback (most severe phrase wins)
    lowered = text.lower()
    word_severity = [
        (0.90, ("severe", "severely", "major hallucination", "heavily")),
        (0.55, ("moderate", "noticeable", "several ", "significant")),
        (0.25, ("minor", "small ", "slight", "a few", "low severity", "low")),
        (0.05, ("no visible", "no geometric", "clean", "well-defined",
                "coherent", "intact", "no issues", "simple, solid")),
    ]
    for score, phrases in word_severity:
        if any(p in lowered for p in phrases):
            return score, text.strip()

    # Nothing matched — flag it rather than defaulting to "clean".
    return 0.3, "parse_uncertain"


def _resolve_conv_mode(model_name: str) -> str:
    name = model_name.lower()
    if "llama-2" in name:
        return "llava_llama_2"
    if "mistral" in name:
        return "mistral_instruct"
    if "v1.6-34b" in name:
        return "chatml_direct"
    if "v1" in name:
        return "llava_v1"
    if "mpt" in name:
        return "mpt"
    return "llava_v0"
