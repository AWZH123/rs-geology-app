# -*- coding: utf-8 -*-
from .prospectivity import (
    random_forest_prospectivity,
    xgboost_prospectivity,
    prospectivity_map,
    spatial_train_test_split,
)
from .explain import shap_explain
from .io_model import save_model, load_model
from .cv import run_spatial_cv, plot_spatial_cv
from .ensemble import (
    ensemble_proba,
    calibrate_classifier,
    permutation_sensitivity,
    plot_calibration,
    plot_sensitivity,
)
from .trinity import (
    trinity_roles_default,
    categorize_evidence,
    weighted_trinity_map,
    plot_trinity,
)
from .targeting import (
    extract_targets,
    rank_targets,
    targets_to_csv,
    plot_targets,
)
from .sampling import (
    sample_negative_points,
    geo_coords_to_pixels,
    sampling_summary,
    plot_sampling,
)
from .independent_validation import (
    bootstrap_auc,
    spatial_block_auc,
    omission_analysis,
    plot_independent_validation,
)
from .volume import (
    make_volume_grid,
    build_volume_stack,
    volume_predict_map,
    volume_max_projection,
    volume_vertical_profile,
    plot_volume_slices,
    plot_depth_profile,
)
