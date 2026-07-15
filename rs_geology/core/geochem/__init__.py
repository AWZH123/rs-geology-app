# -*- coding: utf-8 -*-
from .grade import grade_analysis
from .harker import harker_diagram, afm_diagram
from .ree import ree_pattern, ree_parameters, eu_anomaly, ce_anomaly
from .spider import spider_diagram
from .garnet import garnet_triangle_plot
from .distribution import element_distribution
from .tas_afm import tas_diagram, classify_tas, classify_tas_complete, tas_classify_df
from .cipw import cipw_norm, saturation_index
from .tectonic import (
    pearce_spider_data,
    nb_y_discrimination,
    rb_yb_ta_discrimination,
    nb_y_rb_discrimination,
    ta_yb_discrimination,
)
from .anomaly import (
    anomaly_threshold,
    element_anomaly_stats,
    enrichment_factor,
    correlation_matrix,
    hierarchical_cluster,
    dispersion_pattern,
)
