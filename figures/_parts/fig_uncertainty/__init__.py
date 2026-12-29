"""fig-uncertainty: does the density gain track how well ordered the crystal is?

One figure is kept, `uncertainty-combined-contactb-combined` in figures/fig-uncertainty/motivation/:
B-factor decoding at three levels (left, three_level.py) beside the CoDE − CoE affinity Spearman
binned on the 5 Å contact B factor (right, motivation_variants.combined_contact).

The registered figure reads the published tables directly.
"""
from draw import figure


@figure("fig-uncertainty-combined", folder="fig-uncertainty/motivation", isolate=True)
def draw_uncertainty_combined(out):
    """Three-level B-factor decoding beside the affinity gain binned on contact B, from saved tables."""
    import pandas as pd
    from . import motivation_variants as variants, three_level
    from .paths import RANKING_METRICS

    folder = RANKING_METRICS.parent / "ranking-by-metric-filtered-cl3"
    ranked = pd.read_csv(folder / "fixed-interface5-b-20-30-ranking.csv")
    contacts = pd.read_csv(folder / "interface-b-factor-5A.csv")
    groups = three_level.published_groups()
    previous = variants.CONTACT
    try:
        variants.CONTACT = three_level.KEY
        variants.combined_contact(
            None, ranked, distribution_frame=contacts, left_panel="three-level",
            decoding_groups=groups, show_bin_labels=False,
        )
    finally:
        variants.CONTACT = previous
