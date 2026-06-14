"""
Runtime brand-style switching for SDXL via LoRA adapters.

Loads multiple trained brand-style LoRA adapters into one SDXL pipeline and
swaps / blends them at generation time. Two ways to choose a style:

  * explicit   — `set_style("acme")` or blend `set_style({"acme": 0.7, "lux": 0.4})`
  * by token   — if a prompt contains a registered trigger token (e.g.
                 "<acme-style>"), that adapter is auto-activated.

Multiple adapters can be active simultaneously (weighted blend) thanks to
diffusers' `set_adapters`. Adapters are lazy-loaded on first use and cached, so
switching back to a previously-used style is instant.

Example
-------
    from pipelines.inference.style_library import StyledSDXLGenerator
    from pipelines.inference.sdxl_generator import GenerationConfig

    gen = StyledSDXLGenerator()                 # reads models/registry/styles.json
    # token in the prompt auto-selects the brand:
    res = gen.generate(GenerationConfig(
        prompt="a tailored trench coat, <acme-style>", seed=1))
    # or blend two brands explicitly:
    gen.set_style({"acme": 0.6, "lux": 0.5})
    res = gen.generate(GenerationConfig(prompt="a silk gown", seed=1))
"""

from __future__ import annotations

import logging
from pathlib import Path

from models.registry.style_manifest import StyleEntry, list_styles, load_manifest
from pipelines.inference.sdxl_generator import GenerationConfig, GenerationResult, SDXLGenerator

log = logging.getLogger("style_library")


class StyleLibrary:
    """Manages LoRA adapters on a loaded diffusers SDXL pipeline."""

    def __init__(self, pipe, manifest_path: str | Path = "models/registry/styles.json"):
        self.pipe = pipe
        self.manifest_path = manifest_path
        self._entries: dict[str, StyleEntry] = {
            e.name: e for e in list_styles(manifest_path)
        }
        self._loaded: set[str] = set()
        self._active: list[str] = []
        log.info("Style library: %d registered (%s)",
                 len(self._entries), ", ".join(self._entries) or "none")

    # -- registry ----------------------------------------------------------- #
    def reload_manifest(self) -> None:
        self._entries = {e.name: e for e in list_styles(self.manifest_path)}

    def available(self) -> list[str]:
        return sorted(self._entries)

    def trigger_tokens(self) -> dict[str, str]:
        """Map trigger_token -> style name for all registered styles."""
        return {e.trigger_token: name for name, e in self._entries.items()}

    # -- loading ------------------------------------------------------------ #
    def _ensure_loaded(self, name: str) -> None:
        if name in self._loaded:
            return
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(
                f"Unknown style {name!r}. Available: {', '.join(self.available()) or 'none'}"
            )
        log.info("Loading LoRA adapter '%s' from %s", name, entry.adapter_path)
        self.pipe.load_lora_weights(
            entry.adapter_path, weight_name=entry.weight_name, adapter_name=name
        )
        self._loaded.add(name)

    def preload_all(self) -> None:
        for name in self._entries:
            self._ensure_loaded(name)

    # -- activation / blending --------------------------------------------- #
    def set_style(self, style: str | dict[str, float] | list[str] | None) -> list[str]:
        """
        Activate one style, a list of styles, or a weighted blend.

        Returns the list of active style names. Passing None disables all LoRA.
        """
        if not style:
            self.clear_style()
            return []

        if isinstance(style, str):
            names, weights = [style], None
        elif isinstance(style, dict):
            names = list(style.keys())
            weights = [style[n] for n in names]
        else:  # list
            names, weights = list(style), None

        for n in names:
            self._ensure_loaded(n)
        if weights is None:
            weights = [self._entries[n].weight for n in names]

        self.pipe.set_adapters(names, adapter_weights=weights)
        self._active = names
        log.info("Active style(s): %s",
                 ", ".join(f"{n}={w:.2f}" for n, w in zip(names, weights)))
        return names

    def clear_style(self) -> None:
        """Disable all LoRA influence (base SDXL only)."""
        self._active = []
        if hasattr(self.pipe, "disable_lora"):
            try:
                self.pipe.disable_lora()
            except Exception:  # noqa: BLE001 — no adapters loaded yet
                pass
        log.info("Styles cleared (base model).")

    @property
    def active(self) -> list[str]:
        return list(self._active)

    # -- token detection ---------------------------------------------------- #
    def detect_from_prompt(self, prompt: str) -> list[str]:
        """Return registered style names whose trigger token appears in prompt."""
        hits = [name for tok, name in self.trigger_tokens().items() if tok and tok in prompt]
        # Preserve manifest order, dedup.
        return list(dict.fromkeys(hits))

    def apply_from_prompt(self, prompt: str) -> list[str]:
        """Auto-activate any styles whose trigger token is in the prompt."""
        names = self.detect_from_prompt(prompt)
        if names:
            self.set_style(names)
        return names


class StyledSDXLGenerator(SDXLGenerator):
    """SDXLGenerator with brand-style LoRA switching built in."""

    def __init__(self, *args, manifest_path: str = "models/registry/styles.json", **kwargs):
        super().__init__(*args, **kwargs)
        self.manifest_path = manifest_path
        self._styles: StyleLibrary | None = None

    @property
    def styles(self) -> StyleLibrary:
        """Lazily build the style library once the pipeline is loaded."""
        if self._styles is None:
            self.load()  # ensures self._pipe exists
            self._styles = StyleLibrary(self._pipe, self.manifest_path)
        return self._styles

    def set_style(self, style) -> list[str]:
        return self.styles.set_style(style)

    def clear_style(self) -> None:
        self.styles.clear_style()

    def generate(
        self,
        config: GenerationConfig,
        auto_style: bool = True,
    ) -> GenerationResult:
        """
        Generate, auto-activating any brand style whose trigger token is in the
        prompt. Set `auto_style=False` to keep the currently-set style instead.
        """
        if auto_style:
            applied = self.styles.apply_from_prompt(config.prompt)
            if not applied:
                log.debug("No trigger token in prompt; using current style %s",
                          self.styles.active or "(base)")
        result = super().generate(config)
        result.metadata["active_styles"] = self.styles.active
        return result
