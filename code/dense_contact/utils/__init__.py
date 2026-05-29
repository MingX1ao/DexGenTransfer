from .analysis import (
    ContactRegion,
    RegionExtractionResult,
    evaluate_surface_sample,
    extract_high_contact_regions,
    predict_surface_scores,
    select_high_contact_vertices,
)
from .common import (
    binary_auprc,
    pearson_correlation,
    sample_local_patch,
    sample_surface_queries,
    topk_recall,
    validate_finite_scalar,
    validate_numpy_array,
    validate_torch_tensor,
)
from .datasets import (
    CanonicalSurfaceContactSample,
    DexGraspNetContactDistanceDataset,
    GrabContactMapDataset,
    GrabContactRegionSetDataset,
    GrabQueryDataset,
    GrabRegionSetEntry,
    collate_grab_contact_region_set_batch,
    load_dex_sample,
    load_grab_sample,
    make_contact_dataset,
)
from .models import (
    AffordanceQueryDecoder,
    ObjectRegionEncoder,
    PointNetFeaturePropagator,
    PointNetPlusPlusEncoder,
    PointNetPlusPlusHierarchy,
    RegionConditionedAffordanceCVAE,
    RegionConditionedAffordanceCVAEOutput,
)
from .training import RegionCVAELoss, compute_region_cvae_loss, gaussian_kl_divergence
