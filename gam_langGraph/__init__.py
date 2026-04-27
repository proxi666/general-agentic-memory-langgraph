"""Compatibility shim for the former ``gam_langGraph`` package name."""

from gam_langgraph import *  # noqa: F401,F403
from gam_langgraph import __all__, __version__  # noqa: F401

import gam_langgraph as _new_package

# Let imports such as ``gam_langGraph.state.stores`` resolve to the lowercase
# package tree without copying every submodule.
__path__ = _new_package.__path__
