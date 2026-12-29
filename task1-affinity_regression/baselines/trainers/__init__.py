"""One implementation per native training family."""

from .standard import AEV, CheapNet, DTA, GeoSSL, HBGSA, HonestAffinity, IPNet, DSMBind, Nesso
from .checkpoints import GET, ProFSA, TargetDiff
from .bindnet import BindNet

TRAINERS = {
    "aevplig": AEV,
    "cheapnet": CheapNet,
    "dta": DTA,
    "geossl": GeoSSL,
    "hbgsa": HBGSA,
    "honestaffinity": HonestAffinity,
    "ipnet": IPNet,
    "dsmbind": DSMBind,
    "nesso": Nesso,
    "get": GET,
    "profsa": ProFSA,
    "targetdiff": TargetDiff,
    "bindnet": BindNet,
}
