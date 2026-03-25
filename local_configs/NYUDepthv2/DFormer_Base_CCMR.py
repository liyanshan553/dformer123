from .DFormer_Base import *

C.use_ccmr = True
C.ccmr_stages = [False, True, True, False]
C.ccmr_cfg = dict(
    reduction=4,
    min_channels=16,
    use_consistency=True,
    use_conflict=True,
    use_coord_gate=True,
    bidirectional=True,
    use_residual=True,
)
