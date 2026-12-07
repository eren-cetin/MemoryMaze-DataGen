"""The wall-colour block partition, in one place.

memory_maze tiles the maze into a fixed 3x3 grid of wall-colour regions
(``maze.py:_block_variations``, ``nblocks = 3``) whatever the maze size, so colour information
stays at 9 regions while area grows -- at 45x45 one colour spans a 15x15 area. Here the count
scales instead, holding the block side near 6 cells.

Both generation paths must agree, or the re-render and the retrieval builder drift apart:
``env.patches.scale_wall_blocks`` patches memory_maze for the plain env, and
``env.fixed_layout`` reimplements the tiling for the re-render. Both import from here.

15x15 keeps memory_maze's stock 3x3 tiling and ``'0'``-``'9'`` chars (``nblocks_for(17) == 3``).
"""

from __future__ import annotations

import string

# Chars that may label a wall in labmaze's entity layer. '*' is the default wall char and
# ' ' / 'P' / 'G' are floor / spawn / object tokens, so all four are excluded. Verified that
# labmaze accepts and round-trips digits, lowercase and the remaining uppercase.
WALL_CHARS = (
    string.digits
    + string.ascii_lowercase
    + "".join(c for c in string.ascii_uppercase if c not in "PG")
)

_STOCK_NBLOCKS = 3   # memory_maze's hardcoded value; the floor, so 15x15 never changes
_STOCK_CHARS = 10    # memory_maze registers '0'-'9', and that count fixes the RNG draw order
_TARGET_SIDE = 6     # cells per block side, chosen so 15x15 (side 5.67) keeps nblocks 3

# One char per region, so the cap is how many chars there are.
MAX_NBLOCKS = int(len(WALL_CHARS) ** 0.5)


def nblocks_for(n: int) -> int:
    """Blocks per axis for an entity grid of side ``n`` (= inner maze size + 2)."""
    return max(_STOCK_NBLOCKS, min(MAX_NBLOCKS, int(n) // _TARGET_SIDE))


def block_chars_for(n: int) -> str:
    """The ``nblocks**2`` chars the tiling assigns, in block order."""
    nb = nblocks_for(n)
    return WALL_CHARS[: nb * nb]


def wall_chars_for(n: int) -> str:
    """The chars to register textures for, in registration order.

    Never fewer than memory_maze's 10: the per-char texture draw walks the registry in order
    (memory_maze's ``maze.py``), so keeping ``'0'``-``'9'`` first and appending extras leaves the
    draws for a 15x15 maze untouched.
    """
    return WALL_CHARS[: max(_STOCK_CHARS, nblocks_for(n) ** 2)]
