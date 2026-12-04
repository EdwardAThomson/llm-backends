"""Prompt cache points: one marker a caller puts in a prompt, honored per provider.

A caller that sends many prompts sharing a long beginning (StoryDaemon writes a
scene one paragraph per call, each call carrying the same brief and all the
prose so far) pays for that beginning again on every call unless the provider
caches it. OpenAI and Gemini cache a repeated prefix by themselves; Anthropic
caches only where the request marks a cache point, and only at the boundary
between content blocks.

So a caller puts ``CACHE_BREAK`` where the stable part ends and between the
pieces that grow from call to call, and this module turns it into what each
provider needs:

- Anthropic (direct, or through OpenRouter for an ``anthropic/`` model): the
  prompt becomes one text block per piece, with a cache point on the first
  break (the part that never changes) and on the last (everything so far).
  The pieces between are only block boundaries, which Anthropic's lookback
  walks to find the previous call's cache entry, so a prompt that grew by one
  piece still reads the earlier call's cache.
- Every other backend: the markers are removed, so the prompt is the text
  alone and the provider's own prefix caching applies.

A prompt without the marker is sent exactly as before, byte for byte, on
every backend (the analyzer's payload-equality test depends on that).

Stdlib only.
"""

from typing import Any, Dict, List, Union

# A private-use character, so it can never occur in real text.
CACHE_BREAK = ""

# Anthropic allows four cache points per request; this module uses at most two.
_CACHE_CONTROL = {"type": "ephemeral"}


def has_cache_breaks(text: Any) -> bool:
    return isinstance(text, str) and CACHE_BREAK in text


def strip_cache_breaks(text: Any) -> Any:
    """The prompt with every marker removed (non-strings pass through)."""
    if not has_cache_breaks(text):
        return text
    return text.replace(CACHE_BREAK, "")


def anthropic_content(text: Any) -> Union[str, List[Dict[str, Any]]]:
    """Message content for an Anthropic-shaped request.

    Unmarked text is returned unchanged (a plain string). Marked text becomes
    a list of text blocks, one per non-empty piece, with ``cache_control`` on
    the block that ends at the first marker and on the block that ends at the
    last marker. Text after the last marker is the varying tail and carries
    no cache point.
    """
    if not has_cache_breaks(text):
        return text
    pieces = text.split(CACHE_BREAK)
    blocks: List[Dict[str, Any]] = []
    # Index of the block that ends at each marker, in marker order.
    ends_at_marker: List[int] = []
    for i, piece in enumerate(pieces):
        if piece:
            blocks.append({"type": "text", "text": piece})
        if i < len(pieces) - 1 and blocks:
            ends_at_marker.append(len(blocks) - 1)
    for idx in {ends_at_marker[0], ends_at_marker[-1]} if ends_at_marker else ():
        blocks[idx]["cache_control"] = dict(_CACHE_CONTROL)
    if not blocks:
        return ""
    return blocks
