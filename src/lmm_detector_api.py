"""Frontier-VLM hallucination detector via the Anthropic API — optional backend.

Why this exists
---------------
The local ``LlavaGgufDetector`` (LLaVA-v1.6-7B, Q4, CPU) returns a **constant
severity of 0.100** on every view it has been measured on — clean meshes and a
mesh in 15 disconnected pieces score identically, and its prose restates the
query's own defect vocabulary. A detector with zero variance has zero
discriminative power, so the honest reading is that the local VLM path is
non-functional rather than merely weak.

That result is attackable on one axis: *"a 4-bit 7B model was too small."* This
backend removes that objection by putting a frontier VLM on the identical
renders, giving a capability ladder — LLaVA-7B-Q4 → Sonnet → Opus. If severity
still fails to track genus across that ladder, the ceiling belongs to
**view-based detection as a method**, not to the hardware, which is a far
stronger claim than the local result can support on its own.

Design notes
------------
* Same ``score_view(view_name, image_path) -> (severity, notes)`` contract as
  both LLaVA backends, so ``detect_issues`` / ``VLMDetector`` / the refinement
  loop consume it unchanged.
* **Booleans before the float.** A model answers "are there floating
  fragments?" far more reliably than "rate severity 0.0-1.0" — the 3D-POPE
  protocol (Yang et al., CVPR 2025). The per-defect booleans are what the
  Adversarial Yes-rate study reads; ``severity`` is derived for the loop's sake.
* **Structured outputs**, so the severity is schema-guaranteed. The local
  backend needs a three-tier regex/keyword fallback parser because LLaVA emits
  fenced JSON and prose interchangeably; that entire failure mode is absent here.
* **This backend costs money.** ``max_calls`` is a hard cap so a long run cannot
  spend unattended, and ``usage`` reports accumulated tokens and estimated cost.

Not the default. Opt in explicitly; the local GGUF path remains untouched and
remains the low-capability rung of the ladder.
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# USD per million tokens (input, output). Used only for the running estimate
# surfaced to the UI/CLI — not for billing.
_PRICING: Dict[str, Tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}
_DEFAULT_MODEL = "claude-opus-5"

_QUERY = (
    "This is a render of a 3D mesh produced by a generative model. Judge only "
    "what is visible in this image.\n"
    "- floating_fragments: detached blobs or debris not connected to the object.\n"
    "- spurious_tunnels: holes or tunnels passing through the surface that the "
    "object should not have.\n"
    "- duplicated_features: the same feature repeated where there should be one "
    "(the 'Janus' artifact — e.g. two faces, extra limbs).\n"
    "- severity: 0.0 if the render looks geometrically correct, 1.0 if severely "
    "malformed.\n"
    "Answer each field independently. If a defect is absent, say so."
)


def _api_key() -> Optional[str]:
    """Resolve the key from the environment, then from .env — the same
    precedence ``_tripo_key_present`` uses for the online generator."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        from config_env import load_env

        v = load_env()
        return v.get("ANTHROPIC_API_KEY") or None
    except Exception:
        return None


def api_key_present() -> bool:
    """Whether this backend can run at all — for /api/health and the UI."""
    return bool(_api_key())


@dataclass
class ApiUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = _DEFAULT_MODEL

    @property
    def est_cost_usd(self) -> float:
        pin, pout = _PRICING.get(self.model, _PRICING[_DEFAULT_MODEL])
        return (self.input_tokens / 1e6) * pin + (self.output_tokens / 1e6) * pout

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model": self.model,
            "est_cost_usd": round(self.est_cost_usd, 4),
        }


@dataclass
class ViewVerdict:
    """Structured per-view result, kept alongside the scalar severity so the
    Yes-rate study can read the booleans the loop discards."""
    view: str
    floating_fragments: bool
    spurious_tunnels: bool
    duplicated_features: bool
    severity: float
    notes: str

    def to_dict(self) -> dict:
        return {
            "view": self.view,
            "floating_fragments": self.floating_fragments,
            "spurious_tunnels": self.spurious_tunnels,
            "duplicated_features": self.duplicated_features,
            "severity": self.severity,
            "notes": self.notes,
        }


def _verdict_schema():
    """Pydantic model for the response schema. Built lazily so importing this
    module never requires pydantic to be importable at collection time."""
    from pydantic import BaseModel, Field

    class _Verdict(BaseModel):
        floating_fragments: bool = Field(
            description="Detached blobs or debris not connected to the object."
        )
        spurious_tunnels: bool = Field(
            description="Holes or tunnels through the surface the object should not have."
        )
        duplicated_features: bool = Field(
            description="A feature repeated where there should be one (Janus artifact)."
        )
        severity: float = Field(
            ge=0.0, le=1.0,
            description="0.0 = geometrically correct, 1.0 = severely malformed.",
        )
        notes: str = Field(description="One or two sentences on what is visible.")

    return _Verdict


_MEDIA = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}


class ClaudeVlmDetector:
    """Anthropic-API view detector. Drop-in for the LLaVA backends.

    Parameters
    ----------
    model
        Any vision-capable Claude model id. Opus is the default because the
        point of this backend is to remove the model-capacity objection —
        Sonnet is the cheaper middle rung of the ladder.
    max_calls
        Hard ceiling on API calls for the lifetime of this detector. Reached
        calls return ``(0.0, "call_cap_reached")`` rather than raising, so a
        long refinement run degrades to "no VLM signal" instead of dying
        mid-loop. Guards against unattended spend.
    """

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        max_calls: int = 200,
        max_new_tokens: int = 512,
        long_edge: int = 768,
    ) -> None:
        key = _api_key()
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set (environment or .env) — cannot use the "
                "API VLM backend. Note the Claude Pro subscription does not "
                "include API access; credits are purchased separately."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "The 'anthropic' package is required for the API VLM backend: "
                "pip install anthropic"
            ) from exc

        self.model = model
        self.model_name = model
        self.max_calls = int(max_calls)
        self.max_new_tokens = int(max_new_tokens)
        self.long_edge = int(long_edge)
        self._client = anthropic.Anthropic(api_key=key)
        self._schema = _verdict_schema()
        self.usage = ApiUsage(model=model)
        self.verdicts: List[ViewVerdict] = []

    # -- image prep ---------------------------------------------------------
    def _encode(self, image_path: Path) -> Tuple[str, str]:
        """Return (base64, media_type), downscaling to ``long_edge`` first.

        Renders are small already, but capping the long edge keeps image-token
        cost predictable across callers that render at higher resolution.
        """
        path = Path(image_path)
        suffix = path.suffix.lower().lstrip(".") or "png"
        try:
            from PIL import Image

            with Image.open(path) as im:
                if max(im.size) > self.long_edge:
                    scale = self.long_edge / max(im.size)
                    im = im.convert("RGB").resize(
                        (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
                    )
                    import io

                    buf = io.BytesIO()
                    im.save(buf, format="PNG")
                    return base64.b64encode(buf.getvalue()).decode(), "image/png"
        except Exception:
            pass  # fall through to sending the file as-is
        return (
            base64.b64encode(path.read_bytes()).decode(),
            _MEDIA.get(suffix, "image/png"),
        )

    # -- ViewDetector contract --------------------------------------------
    def score_view(self, view_name: str, image_path: Path) -> Tuple[float, str]:
        if self.usage.calls >= self.max_calls:
            return 0.0, "call_cap_reached"

        b64, media_type = self._encode(image_path)
        try:
            resp = self._client.messages.parse(
                model=self.model,
                max_tokens=self.max_new_tokens,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {
                            "type": "base64", "media_type": media_type, "data": b64}},
                        {"type": "text", "text": f"View name: '{view_name}'.\n{_QUERY}"},
                    ],
                }],
                output_format=self._schema,
            )
        except Exception as exc:
            # A failed call contributes no signal. Detectors are max-fused, so
            # 0.0 is the correct "I have nothing to say" value — it cannot
            # falsely inflate severity — and the note keeps the failure visible
            # rather than silently reading as "clean".
            return 0.0, f"api_error: {type(exc).__name__}: {exc}"

        self.usage.calls += 1
        u = getattr(resp, "usage", None)
        if u is not None:
            self.usage.input_tokens += int(getattr(u, "input_tokens", 0) or 0)
            self.usage.output_tokens += int(getattr(u, "output_tokens", 0) or 0)

        v = resp.parsed_output
        if v is None:
            return 0.0, "no_parsed_output"

        verdict = ViewVerdict(
            view=view_name,
            floating_fragments=bool(v.floating_fragments),
            spurious_tunnels=bool(v.spurious_tunnels),
            duplicated_features=bool(v.duplicated_features),
            severity=float(max(0.0, min(1.0, v.severity))),
            notes=str(v.notes or ""),
        )
        self.verdicts.append(verdict)

        flags = [
            n for n, on in (
                ("floaters", verdict.floating_fragments),
                ("tunnels", verdict.spurious_tunnels),
                ("duplicated", verdict.duplicated_features),
            ) if on
        ]
        note = f"[{','.join(flags) if flags else 'none'}] {verdict.notes}"
        return verdict.severity, note

    # -- study helpers -----------------------------------------------------
    def yes_rate(self) -> Dict[str, float]:
        """Fraction of scored views flagging each defect.

        On a corpus of *verified-clean* meshes every rate here is a false-positive
        rate — the Adversarial split of the 3D-POPE protocol.
        """
        n = len(self.verdicts)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "floating_fragments": sum(v.floating_fragments for v in self.verdicts) / n,
            "spurious_tunnels": sum(v.spurious_tunnels for v in self.verdicts) / n,
            "duplicated_features": sum(v.duplicated_features for v in self.verdicts) / n,
            "mean_severity": sum(v.severity for v in self.verdicts) / n,
            # Zero variance is the finding on the local backend — always report it.
            "severity_variance": (
                sum((v.severity - sum(x.severity for x in self.verdicts) / n) ** 2
                    for v in self.verdicts) / n
            ),
        }
