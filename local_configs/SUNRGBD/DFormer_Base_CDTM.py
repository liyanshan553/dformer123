from .DFormer_Base import *

C.use_cdtm = True
C.cdtm_stages = [False, True, True, False]
C.cdtm_cfg = dict(
    reduction=4,
    min_channels=8,
    use_conflict=True,
    use_depth_instability=True,
)
