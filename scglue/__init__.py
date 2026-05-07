r"""
SAPG implementation, kept under the ``scglue`` import path for compatibility.
"""

try:
    from importlib.metadata import version as _metadata_version
except ModuleNotFoundError:
    from pkg_resources import get_distribution

    def _metadata_version(name):
        return get_distribution(name).version


name = "scglue"
display_name = "SAPG"
__version__ = "0.4.1"


def version(package_name: str) -> str:
    if package_name == name:
        return __version__
    return _metadata_version(package_name)


from . import data, genomics, graph, models, num, plot
from .utils import config, log
