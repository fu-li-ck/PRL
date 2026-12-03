from __future__ import annotations

import sys

import types

class ConfigDict(dict):
    """Subset of ml_collections.ConfigDict used by SCTransNet."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value

def ensure_ml_collections() -> None:
    try:
        __import__("ml_collections")
    except ModuleNotFoundError:
        module = types.ModuleType("ml_collections")
        module.ConfigDict = ConfigDict
        sys.modules["ml_collections"] = module
