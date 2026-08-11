# -*- coding: utf-8 -*-
"""规范成图模块。"""

from .cartography import (
    make_prospectivity_map,
    make_alteration_composite,
    make_evidence_overview,
    save_figure_png,
)

__all__ = [
    'make_prospectivity_map',
    'make_alteration_composite',
    'make_evidence_overview',
    'save_figure_png',
]
