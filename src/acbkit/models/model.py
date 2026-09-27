"""Various space and tracking moments models such as 
NearestOpponents
Hungarian matchup
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from acbkit.paths import Cache


@dataclass(frozen=True)
class Model:
    """Base class for all the models. It takes ....
    The initial check for the model is that the tracking frames are correctly oriented??
    but i havent yet passed the frames as input mmmm
    """

    cache: Cache = field(repr=False)