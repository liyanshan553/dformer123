from .DFormer_Base_CCMR_CDTM import *

C.use_hcrr = True
C.hcrr_src_stages = [1, 2]
C.hcrr_sep_weight = 0.001
C.hcrr_cfg = dict(
    state_ch=16,
    route_depth=True,
    route_ccmr=True,
    use_sep_loss=True,
)
