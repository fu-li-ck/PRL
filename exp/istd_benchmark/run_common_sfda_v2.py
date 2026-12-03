from __future__ import annotations

import ast

import math

from pathlib import Path

import random

import cv2

import numpy as np

from PIL import Image

import torch

from torch import nn

def released_definitions(path, names):
    """Load only listed definitions; never execute a vendor training CLI."""
    tree = ast.parse(Path(path).read_text())
    body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert {node.name for node in body} == set(names)
    scope = dict(torch=torch, nn=nn, np=np, cv2=cv2, math=math, random=random, Image=Image)
    exec(compile(ast.Module(body=body, type_ignores=[]), path, 'exec'), scope)
    return scope

def _set_mode(net, mode):
    if hasattr(net.core, 'model') and hasattr(net.core.model, 'mode'):
        net.core.model.mode = mode
