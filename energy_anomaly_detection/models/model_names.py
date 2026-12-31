"""Check model names with Ollama's library and suggest the right one for a typing mistake."""

from __future__ import annotations

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import difflib
import re
from functools import lru_cache
from typing import Iterable

import requests

LIBRARY = "https://ollama.com/library"
REGISTRY = "https://registry.ollama.ai/v2"


def split_name(name: str) -> tuple[str, str]:
    base, _, version = name.partition(":")
    return base, version or "latest"


@lru_cache(maxsize=None)
def _manifest(name: str) -> requests.Response:
    base, version = split_name(name)
    path = base if "/" in base else f"library/{base}"
    return requests.get(f"{REGISTRY}/{path}/manifests/{version}", timeout=8)


def _status(name: str) -> int:
    return _manifest(name).status_code


def same_model(one: str, other: str) -> bool | None:
    """Return whether two names stand for the same files, such as qwen3.8:latest and qwen3.8:27b. None when unknown."""
    if split_name(one)[0] != split_name(other)[0]:
        return False
    if one.count("/") > 1:
        return None  # From another website, such as hf.co
    try:
        manifests = [_manifest(one), _manifest(other)]
    except requests.RequestException:
        return None
    return manifests[0].content == manifests[1].content if all(answer.ok for answer in manifests) else None


@lru_cache(maxsize=None)
def _page(address: str) -> str:
    response = requests.get(address, timeout=8)
    if response.status_code == 404:
        return ""
    response.raise_for_status()
    return response.text


def exists(name: str) -> bool | None:
    """Return whether Ollama offers this model, or None when that cannot be checked, such as without internet."""
    if name.count("/") > 1:
        return None  # From another website, such as hf.co
    try:
        return {200: True, 404: False}.get(_status(name))
    except requests.RequestException:
        return None


def _library() -> list[str]:
    return list(dict.fromkeys(re.findall(r'href="/library/([\w.-]+)"', _page(LIBRARY))))


def _versions(base: str) -> list[str]:
    return list(dict.fromkeys(re.findall(rf'/library/{re.escape(base)}:([\w.-]+)', _page(f"{LIBRARY}/{base}/tags"))))


def suggest(name: str, installed: Iterable[str] = (), limit: int = 5) -> list[str]:
    """Return existing models with a similar name, the most likely first."""
    base, version = split_name(name.lower())
    found = [model for model in installed if model.lower() == f"{base}:{version}"]
    # A version typed with a dash, such as llama3.1-8b
    dashed = re.fullmatch(r"(.+?)-(\d[\w.]*b(?:-.*)?)", base) if ":" not in name or version == "latest" else None
    try:
        library = _library()
        if dashed and base not in library:
            base, version = dashed.groups()
        bases = [base] if base in library else difflib.get_close_matches(base, library, n=3, cutoff=0.6)
        for close in bases:
            versions = _versions(close)
            if version in versions:
                found.append(f"{close}:{version}")
            else:
                # Short names are the ones people use; the others are special builds of the same model
                near = difflib.get_close_matches(version, versions, n=2, cutoff=0.5)
                usual = sorted((v for v in versions if "-" not in v), key=lambda v: v != "latest")
                found += [f"{close}:{v}" for v in dict.fromkeys([*near, *usual[:3 if len(bases) == 1 else 1]])]
    except requests.RequestException:
        pass
    found += difflib.get_close_matches(name, list(installed), n=2, cutoff=0.7)
    return list(dict.fromkeys(found))[:limit]
