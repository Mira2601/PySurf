# -*- coding: utf-8 -*-

"""Top-level package for pysurf."""

__author__ = """Maximilian F.S.J. Menger, Johannes Ehrmaier"""
__email__ = "maximilian.menger@pci.uni-heidelberg.de"
__version__ = "0.1.0"

#
import os

#
from colt import PluginLoader
from .spp.spp import SurfacePointProvider, get_spp
from .spp import AbinitioBase, Model, Interpolator

# load plugins
base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# setup.py records the source directory in source_path.txt, so plugins are
# found even for a non-editable install; fall back to the package location.
_src_file = os.path.join(base, "pysurf", "source_path.txt")
src_base = base
if os.path.isfile(_src_file):
    with open(_src_file, "r") as fh:
        _path = fh.readline().strip()
    if os.path.isdir(_path):
        src_base = _path
core_plugins = os.path.join(src_base, "core_plugins")
user_plugins = os.path.join(src_base, "plugins")
# load core plugins
PluginLoader(core_plugins, ignorefile="plugins.ini")
# load user plugins
PluginLoader(user_plugins, ignorefile="plugins.ini")
