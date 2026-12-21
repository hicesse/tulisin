"""tulisin — Local deterministic document-to-handwriting renderer."""

from tulisin.api import RenderJobResult, export_pdf, inspect_file, render_file, render_text
from tulisin.config import AppConfig, apply_preset, load_config
from tulisin.vector_exporter import export_diagram_pdf, export_diagram_svg

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "RenderJobResult",
    "__version__",
    "apply_preset",
    "export_diagram_pdf",
    "export_diagram_svg",
    "export_pdf",
    "inspect_file",
    "load_config",
    "render_file",
    "render_text",
]
