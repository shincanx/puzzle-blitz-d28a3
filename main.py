#!/usr/bin/env python3
"""Sliding 15-puzzle optimal solver (minimum number of single-tile slides).

Method
------
A* over packed 64-bit states (one nibble per cell), guided by the maximum
of several additive (disjoint) pattern-database partitions.  Each partition
splits the 15 tiles into disjoint groups; a group's table gives the exact
minimum number of moves of that group's tiles needed to bring them home
when the other tiles are ignored, so the sum over a partition is an
admissible heuristic, and so is the maximum over partitions.

Tables are built at run time with a bitset BFS (one Python int as the
frontier bitset over the 16^k abstract states of a k-tile group), and
groups that are mirror/transpose images of each other share one canonical
table through a position transform.  For hard files a 5-5-5 partition is
added; its tables are kept as gradient bitsets (for each abstract state
and move, whether the move raises the group's exact distance), which
avoids materialising a byte-per-state table for 16^5 states.

Two observations make the search cheap in Python:

* Every partition sum changes by exactly +-1 per slide, so a child's
  heuristic is h+1 if some partition attaining the parent's maximum
  increases, and h-1 otherwise.  Generating a child therefore only needs
  to test the maximal partitions, not recompute every sum.
* A node's partition sums are materialised once, when the node is popped,
  from the parent sums stored in the node, instead of for every generated
  child.

The open list is bucketed by (f, g) with g descending inside each f,
which reproduces heap A* tie-breaking (deepest node first on the f
plateau) at O(1) per push/pop.  Difficulty is estimated from the
Manhattan + linear-conflict value of the input boards: easy files use
two partitions, medium files four, hard files four plus the 5-5-5
partition.  An expansion budget upgrades the mode mid-file if a board
turns out harder than estimated.

Input: boards back to back, each 4 lines of 4 integers (0 = blank).
Output: one integer per board, the minimum number of slides.
"""

import sys

# --------------------------------------------------------------------------
# Board geometry
# --------------------------------------------------------------------------

ADJ = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    _opts = []
    for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _nr, _nc = _r + _dr, _c + _dc
        if 0 <= _nr < 4 and 0 <= _nc < 4:
            _opts.append(_nr * 4 + _nc)
    ADJ.append(tuple(_opts))

# MOVES[blank] = ((tile_cell, nibble_shift, blank-tile_cell, move_key), ...)
MOVES = [tuple((q, 4 * q, blank - q, blank * 16 + q) for q in ADJ[blank])
         for blank in range(16)]

GOAL_STATE = 0
for _t in range(1, 16):
    GOAL_STATE |= _t << (4 * (_t - 1))

# Position transforms used to share canonical pattern tables.
TRANSFORMS = {
    'id': [p for p in range(16)],
    'fliph': [(p // 4) * 4 + (3 - p % 4) for p in range(16)],
    'flipv': [(3 - p // 4) * 4 + p % 4 for p in range(16)],
    'transpose': [(p % 4) * 4 + p // 4 for p in range(16)],
    # Inverse rotation: maps the third column group's goal cells back
    # onto the canonical row1 goal cells.
    'rot270': [(3 - p % 4) * 4 + p // 4 for p in range(16)],
}

# Canonical pattern tables: name -> tiles in slot order (goal cells are
# tile-1, as usual).  Only these are built; every group below is one of
# these under a position transform, with tiles listed in canonical slot
# order.
CANONICAL = {
    'corner4': (1, 2, 5, 6),
    'row0': (1, 2, 3, 4),
    'row1': (5, 6, 7, 8),
    'center4': (2, 3, 6, 7),
    'block3': (11, 12, 15),
    'row3': (13, 14, 15),
    'shift3': (5, 9, 13),
}

# Partitions: list of groups (tiles in canonical slot order, canonical
# table name, transform name).  The groups of a partition are disjoint
# and cover tiles 1..15 (the shift partition's singleton tile 1 uses a
# Manhattan table built directly).
PARTITIONS = {
    'block': [((1, 2, 5, 6), 'corner4', 'id'),
              ((4, 3, 8, 7), 'corner4', 'fliph'),
              ((13, 14, 9, 10), 'corner4', 'flipv'),
              ((11, 12, 15), 'block3', 'id')],
    'row': [((1, 2, 3, 4), 'row0', 'id'),
            ((5, 6, 7, 8), 'row1', 'id'),
            ((9, 10, 11, 12), 'row1', 'flipv'),
            ((13, 14, 15), 'row3', 'id')],
    'col': [((1, 5, 9, 13), 'row0', 'transpose'),
            ((2, 6, 10, 14), 'row1', 'transpose'),
            ((3, 7, 11, 15), 'row1', 'rot270'),
            ((4, 8, 12), 'row3', 'transpose')],
    'shift': [((1,), 'single1', 'id'),
              ((2, 3, 6, 7), 'center4', 'id'),
              ((14, 15, 10, 11), 'center4', 'flipv'),
              ((5, 9, 13), 'shift3', 'id'),
              ((4, 8, 12), 'row3', 'transpose')],
}

# 5-5-5 partition for hard files: two canonical tables (the third group
# is the vertical flip of the first).
P555_CANONICAL = [(1, 2, 3, 5, 6), (4, 7, 8, 11, 12)]
P555_GROUPS = [((1, 2, 3, 5, 6), 0, 'id'),
               ((4, 7, 8, 11, 12), 1, 'id'),
               ((13, 14, 15, 9, 10), 0, 'flipv')]

# Byte expansion table for converting BFS level bitsets to byte tables:
# EXP[b] is the 8 bytes 0/1 for the bits of b, little-endian bit order.
EXP = [bytes(((b >> j) & 1) for j in range(8)) for b in range(256)]


# --------------------------------------------------------------------------
# Pattern table construction (bitset BFS)
# --------------------------------------------------------------------------

def _shift_masks(k):
    """Combined transition masks for a k-tile abstract state space.

    Abstract state index packs the k tile positions as base-16 digits.
    Moving slot i's tile from cell p to an adjacent empty cell q changes
    the index by (q-p) * 16^i.  For each distinct index shift, return
    (shift, mask) where mask has a bit per abstract state from which
    some move with that shift is legal (target cell not occupied by
    another group tile).  BFS frontier expansion is then a handful of
    big-int AND/shift/OR operations per level.
    """
    n = 16 ** k
    full = (1 << n) - 1
    # digit[i][p]: bitmask of states whose slot-i digit equals p.
    digit = []
    for i in range(k):
        stride = 16 ** i
        period = stride * 16
        row = []
        for p in range(16):
            if stride >= 8:
                pat = (b'\x00' * (p * stride // 8) + b'\xff' * (stride // 8)
                       + b'\x00' * ((period - (p + 1) * stride) // 8))
            else:
                v = 1 << p
                pat = bytes((v & 255, v >> 8))
            row.append(int.from_bytes(pat * (n // period), 'little'))
        digit.append(row)
    by_shift = {}
    for i in range(k):
        # complement of "some other slot's digit equals nb", per nb
        free = []
        for nb in range(16):
            occ = 0
            for j in range(k):
                if j != i:
                    occ |= digit[j][nb]
            free.append(full ^ occ)
        weight = 16 ** i
        for p in range(16):
            base = digit[i][p]
            for q in ADJ[p]:
                shift = (q - p) * weight
                by_shift[shift] = by_shift.get(shift, 0) | (base & free[q])
    return list(by_shift.items())


def _bfs_levels(tiles, trans):
    """BFS distance levels (bitsets) from the group's goal state."""
    start = 0
    for i, t in enumerate(tiles):
        start |= (t - 1) << (4 * i)
    frontier = 1 << start
    visited = frontier
    levels = [frontier]
    while True:
        nxt = 0
        for shift, mask in trans:
            src = frontier & mask
            if src:
                nxt |= (src << shift) if shift > 0 else (src >> -shift)
        nxt &= ~visited
        if not nxt:
            return levels
        levels.append(nxt)
        visited |= nxt
        frontier = nxt


def _levels_to_table(levels, k):
    """Convert BFS level bitsets to a bytearray table indexed by state."""
    n = 16 ** k
    tab_int = 0
    for d, bits in enumerate(levels):
        if d == 0:
            continue
        expanded = b''.join(map(EXP.__getitem__,
                                 bits.to_bytes(n // 8, 'little')))
        tab_int += d * int.from_bytes(expanded, 'little')
    return bytearray(tab_int.to_bytes(n, 'little'))


class Tables:
    """Lazily built canonical pattern tables, shared across modes."""

    def __init__(self):
        self.tables = {}
        self._masks = {}
        # Singleton tile 1: Manhattan distance table over its position.
        self.tables['single1'] = bytearray(
            abs(p // 4 - 0) + abs(p % 4 - 0) for p in range(16))

    def get(self, name):
        tab = self.tables.get(name)
        if tab is None:
            tiles = CANONICAL[name]
            k = len(tiles)
            trans = self._masks.get(k)
            if trans is None:
                trans = self._masks[k] = _shift_masks(k)
            tab = _levels_to_table(_bfs_levels(tiles, trans), k)
            self.tables[name] = tab
        return tab


# --------------------------------------------------------------------------
# Partition wiring: per-tile lookup info for the solver
# --------------------------------------------------------------------------

class PartitionSet:
    """Solver-ready info for a list of partitions.

    For each partition p and tile t, info[p][t] is
    (field_shift, field_mask, table, delta_by_move_key) where the group's
    abstract index lives in a bit field of the packed index integer, and
    delta_by_move_key[blank*16+tile_cell] is the change of that index
    when tile t slides into the blank.  pdelta[t][d+4] is the change of
    the whole packed index integer for a slide with blank-tile_cell = d
    (only valid when every group uses the identity transform for t --
    see below), so pdelta is instead keyed by move key as well:
    pdelta[t][move_key].
    """

    def __init__(self, names, tables):
        self.names = names
        self.info = []          # per partition: list over tiles
        self.groups = []        # per partition: list of group descriptors
        field = 0
        pdelta = [[0] * 256 for _ in range(16)]
        # Delta lists depend only on (transform, slot weight); cache and
        # share them instead of rebuilding per tile.
        delta_cache = {}
        for name in names:
            tile_info = [None] * 16
            group_descs = []
            for tiles, canon, tr_name in PARTITIONS[name]:
                tab = tables.get(canon)
                tr = TRANSFORMS[tr_name]
                k = len(tiles)
                mask = (1 << (4 * k)) - 1
                group_descs.append((tiles, tr, field))
                for slot, t in enumerate(tiles):
                    weight = 16 ** slot
                    cache_key = (tr_name, weight)
                    deltas = delta_cache.get(cache_key)
                    if deltas is None:
                        deltas = [(tr[blank] - tr[q]) * weight
                                  for blank in range(16) for q in range(16)]
                        delta_cache[cache_key] = deltas
                    pdelta[t] = [a + (d << field)
                                 for a, d in zip(pdelta[t], deltas)]
                    tile_info[t] = (field, mask, tab, deltas)
                field += 4 * k
            self.info.append(tile_info)
            self.groups.append(group_descs)
        self.pdelta = pdelta

    def root(self, board):
        """Packed group indices and per-partition sums for a board."""
        pos = [0] * 16
        for i, t in enumerate(board):
            pos[t] = i
        packed = 0
        sums = []
        for p, group_descs in enumerate(self.groups):
            total = 0
            for tiles, tr, field in group_descs:
                idx = 0
                for slot, t in enumerate(tiles):
                    idx += tr[pos[t]] * (16 ** slot)
                packed |= idx << field
                # table of any tile in the group (they share it)
                total += self.info[p][tiles[0]][2][idx]
            sums.append(total)
        return packed, sums


# --------------------------------------------------------------------------
# 5-5-5 partition as gradient bitsets
# --------------------------------------------------------------------------

class P555:
    """Gradient sign tables for the 5-5-5 partition.

    grad[canon][slot] is a list over direction+4 of bytes objects; bit
    idx is set iff sliding that slot's tile in that direction from
    abstract state idx raises the group's exact distance.  Root sums are
    read off cumulative BFS level bitsets, which are discarded after the
    roots for all boards are computed.
    """

    def __init__(self):
        trans = _shift_masks(5)
        self.grad = []
        self._cum = []
        for tiles in P555_CANONICAL:
            levels = _bfs_levels(tiles, trans)
            grad = []
            for slot in range(5):
                row = [None] * 9
                for dirp in (1, 4):  # negative dirs derived at lookup
                    delta = dirp * (16 ** slot)
                    g = 0
                    for d in range(len(levels) - 1):
                        nxt = levels[d + 1]
                        shifted = (nxt >> delta) if delta > 0 else (nxt << -delta)
                        g |= levels[d] & shifted
                    row[dirp + 4] = g.to_bytes(131072, 'little')
                grad.append(row)
            self.grad.append(grad)
            cum = 0
            cum_bytes = []
            for lev in levels:
                cum |= lev
                cum_bytes.append(cum.to_bytes(131072, 'little'))
            self._cum.append(cum_bytes)
        # Per-tile info and packed-index deltas, keyed by move key.
        self.info = [None] * 16
        self.pdelta = [[0] * 256 for _ in range(16)]
        self.dirc = {}
        for tr_name in ('id', 'flipv'):
            tr = TRANSFORMS[tr_name]
            self.dirc[tr_name] = [tr[blank] - tr[q]
                                   for blank in range(16) for q in range(16)]
        for gi, (tiles, canon, tr_name) in enumerate(P555_GROUPS):
            tr = TRANSFORMS[tr_name]
            for slot, t in enumerate(tiles):
                self.info[t] = (gi * 20, self.grad[canon][slot], tr_name,
                                16 ** slot)
                weight = 16 ** slot
                for blank in range(16):
                    tb = tr[blank]
                    base = blank * 16
                    for q in range(16):
                        self.pdelta[t][base + q] = \
                            ((tb - tr[q]) * weight) << (gi * 20)

    def root(self, board):
        pos = [0] * 16
        for i, t in enumerate(board):
            pos[t] = i
        packed = 0
        total = 0
        for gi, (tiles, canon, tr_name) in enumerate(P555_GROUPS):
            tr = TRANSFORMS[tr_name]
            idx = 0
            for slot, t in enumerate(tiles):
                idx += tr[pos[t]] * (16 ** slot)
            packed |= idx << (gi * 20)
            for d, cum in enumerate(self._cum[canon]):
                if (cum[idx >> 3] >> (idx & 7)) & 1:
                    total += d
                    break
        return packed, total

    def drop_levels(self):
        self._cum = None


# --------------------------------------------------------------------------
# Difficulty estimate: Manhattan + linear conflicts at the root
# --------------------------------------------------------------------------

def _mdlc(board):
    md = 0
    rows = [[], [], [], []]
    cols = [[], [], [], []]
    for i, t in enumerate(board):
        if t:
            gr, gc = divmod(t - 1, 4)
            r, c = divmod(i, 4)
            md += abs(gr - r) + abs(gc - c)
            if gr == r:
                rows[r].append(gc)
            if gc == c:
                cols[c].append(gr)
    lc = 0
    for seq in rows + cols:
        # 2 * (len - longest increasing subsequence): minimum number of
        # tiles that must leave the line, times two moves each.
        best = 0
        for mask in range(1 << len(seq)):
            prev = -1
            length = 0
            ok = True
            for i, v in enumerate(seq):
                if mask >> i & 1:
                    if v < prev:
                        ok = False
                        break
                    prev = v
                    length += 1
            if ok and length > best:
                best = length
        lc += 2 * (len(seq) - best)
    return md + lc


def _pack_state(board):
    state = 0
    blank = 0
    for i, t in enumerate(board):
        state |= t << (4 * i)
        if t == 0:
            blank = i
    return state, blank


# --------------------------------------------------------------------------
# Solvers.  Node layout (lazy materialisation):
#   (state, blank, prev_blank, g, parent_packed, parent_sums...,
#    move_tile, move_src, move_dst, h)
# parent_sums are the sums of the parent node; this node's sums are
# derived on pop by applying the move.  Root has move_tile = 0 and its
# own sums in place of parent sums.
# Buckets: buckets[f][g] is a stack; curf/curg track the minimum f and,
# inside it, the maximum g with a non-empty stack.  A child has
# f = curf (heuristic dropped) or f = curf + 2 (heuristic rose).
# Returns (answer, expansions), or None if the expansion budget is hit.
# --------------------------------------------------------------------------

def solve2(board, pset, buckets, touched, budget):
    """Two partitions (block + shift) for easy boards."""
    state, blank = _pack_state(board)
    packed, sums = pset.root(board)
    s0, s1 = sums
    h = s0 if s0 > s1 else s1
    buckets[h][0].append((state, blank, 16, 0, packed, s0, s1, 0, 0, 0, h))
    touched.append((h, 0))
    curf, curg = h, 0
    closed = {state: 0}
    exp = 0
    best = 999
    info0, info1 = pset.info
    pdelta = pset.pdelta
    goal = GOAL_STATE
    while curf < best:
        stack = buckets[curf][curg]
        if not stack:
            curg -= 1
            if curg < 0:
                curf += 1
                curg = 95
            continue
        state, blank, prev, g, ppacked, ps0, ps1, tm, src, dst, h = stack.pop()
        if closed.get(state) != g:
            continue
        exp += 1
        if exp > budget:
            return None
        if tm:
            key = dst * 16 + src
            packed = ppacked + pdelta[tm][key]
            sh, m, tab, deltas = info0[tm]
            i = (ppacked >> sh) & m
            s0 = ps0 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info1[tm]
            i = (ppacked >> sh) & m
            s1 = ps1 + tab[i + deltas[key]] - tab[i]
        else:
            packed, s0, s1 = ppacked, ps0, ps1
        ng = g + 1
        hp1, hm1 = h + 1, h - 1
        max0, max1 = s0 == h, s1 == h
        row_cur = buckets[curf]
        row_next = buckets[curf + 2]
        sh_blank = 4 * blank
        for q, sh_q, d, key in MOVES[blank]:
            if q == prev:
                continue
            t = (state >> sh_q) & 15
            ns = state ^ ((t << sh_blank) | (t << sh_q))
            if closed.get(ns, 999) <= ng:
                continue
            inc = False
            if max0:
                sh, m, tab, deltas = info0[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max1:
                sh, m, tab, deltas = info1[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if inc:
                if curf + 2 >= best:
                    continue
                closed[ns] = ng
                if ns == goal:
                    best = ng
                    continue
                stack2 = row_next[ng]
                if not stack2:
                    touched.append((curf + 2, ng))
                stack2.append((ns, q, blank, ng, packed, s0, s1,
                               t, q, blank, hp1))
            else:
                closed[ns] = ng
                if ns == goal:
                    best = ng
                    continue
                stack2 = row_cur[ng]
                if not stack2:
                    touched.append((curf, ng))
                stack2.append((ns, q, blank, ng, packed, s0, s1,
                               t, q, blank, hm1))
                if ng > curg:
                    curg = ng
    return best, exp


def solve4(board, pset, buckets, touched, budget):
    """Four partitions (block + row + col + shift)."""
    state, blank = _pack_state(board)
    packed, sums = pset.root(board)
    s0, s1, s2, s3 = sums
    h = max(sums)
    buckets[h][0].append((state, blank, 16, 0, packed, s0, s1, s2, s3,
                          0, 0, 0, h))
    touched.append((h, 0))
    curf, curg = h, 0
    closed = {state: 0}
    exp = 0
    best = 999
    info0, info1, info2, info3 = pset.info
    pdelta = pset.pdelta
    goal = GOAL_STATE
    while curf < best:
        stack = buckets[curf][curg]
        if not stack:
            curg -= 1
            if curg < 0:
                curf += 1
                curg = 95
            continue
        (state, blank, prev, g, ppacked, ps0, ps1, ps2, ps3,
         tm, src, dst, h) = stack.pop()
        if closed.get(state) != g:
            continue
        exp += 1
        if exp > budget:
            return None
        if tm:
            key = dst * 16 + src
            packed = ppacked + pdelta[tm][key]
            sh, m, tab, deltas = info0[tm]
            i = (ppacked >> sh) & m
            s0 = ps0 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info1[tm]
            i = (ppacked >> sh) & m
            s1 = ps1 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info2[tm]
            i = (ppacked >> sh) & m
            s2 = ps2 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info3[tm]
            i = (ppacked >> sh) & m
            s3 = ps3 + tab[i + deltas[key]] - tab[i]
        else:
            packed, s0, s1, s2, s3 = ppacked, ps0, ps1, ps2, ps3
        ng = g + 1
        hp1, hm1 = h + 1, h - 1
        max0, max1, max2, max3 = s0 == h, s1 == h, s2 == h, s3 == h
        row_cur = buckets[curf]
        row_next = buckets[curf + 2]
        sh_blank = 4 * blank
        for q, sh_q, d, key in MOVES[blank]:
            if q == prev:
                continue
            t = (state >> sh_q) & 15
            ns = state ^ ((t << sh_blank) | (t << sh_q))
            if closed.get(ns, 999) <= ng:
                continue
            inc = False
            if max0:
                sh, m, tab, deltas = info0[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max1:
                sh, m, tab, deltas = info1[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max2:
                sh, m, tab, deltas = info2[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max3:
                sh, m, tab, deltas = info3[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if inc:
                if curf + 2 >= best:
                    continue
                closed[ns] = ng
                if ns == goal:
                    best = ng
                    continue
                stack2 = row_next[ng]
                if not stack2:
                    touched.append((curf + 2, ng))
                stack2.append((ns, q, blank, ng, packed, s0, s1, s2, s3,
                               t, q, blank, hp1))
            else:
                closed[ns] = ng
                if ns == goal:
                    best = ng
                    continue
                stack2 = row_cur[ng]
                if not stack2:
                    touched.append((curf, ng))
                stack2.append((ns, q, blank, ng, packed, s0, s1, s2, s3,
                               t, q, blank, hm1))
                if ng > curg:
                    curg = ng
    return best, exp


def solve5(board, pset, p555, root5, buckets, touched, budget):
    """Four partitions plus the 5-5-5 gradient partition (hard boards)."""
    state, blank = _pack_state(board)
    packed, sums = pset.root(board)
    s0, s1, s2, s3 = sums
    packed5, s4 = root5
    h = max(s0, s1, s2, s3, s4)
    buckets[h][0].append((state, blank, 16, 0, packed, s0, s1, s2, s3,
                          packed5, s4, 0, 0, 0, h))
    touched.append((h, 0))
    curf, curg = h, 0
    closed = {state: 0}
    exp = 0
    best = 999
    info0, info1, info2, info3 = pset.info
    pdelta = pset.pdelta
    info555 = p555.info
    pdelta555 = p555.pdelta
    dirc = p555.dirc
    goal = GOAL_STATE
    while curf < best:
        stack = buckets[curf][curg]
        if not stack:
            curg -= 1
            if curg < 0:
                curf += 1
                curg = 95
            continue
        (state, blank, prev, g, ppacked, ps0, ps1, ps2, ps3,
         ppacked5, ps4, tm, src, dst, h) = stack.pop()
        if closed.get(state) != g:
            continue
        exp += 1
        if exp > budget:
            return None
        if tm:
            key = dst * 16 + src
            packed = ppacked + pdelta[tm][key]
            sh, m, tab, deltas = info0[tm]
            i = (ppacked >> sh) & m
            s0 = ps0 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info1[tm]
            i = (ppacked >> sh) & m
            s1 = ps1 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info2[tm]
            i = (ppacked >> sh) & m
            s2 = ps2 + tab[i + deltas[key]] - tab[i]
            sh, m, tab, deltas = info3[tm]
            i = (ppacked >> sh) & m
            s3 = ps3 + tab[i + deltas[key]] - tab[i]
            packed5 = ppacked5 + pdelta555[tm][key]
            fsh, gradrow, tr_name, weight = info555[tm]
            idx = (ppacked5 >> fsh) & 1048575
            dir_c = dirc[tr_name][key]
            if dir_c > 0:
                gb = gradrow[dir_c + 4]
                up = (gb[idx >> 3] >> (idx & 7)) & 1
            else:
                gb = gradrow[4 - dir_c]
                j = idx + dir_c * weight
                up = 1 - ((gb[j >> 3] >> (j & 7)) & 1)
            s4 = ps4 + 1 if up else ps4 - 1
        else:
            packed, s0, s1, s2, s3 = ppacked, ps0, ps1, ps2, ps3
            packed5, s4 = ppacked5, ps4
        ng = g + 1
        hp1, hm1 = h + 1, h - 1
        max0, max1, max2, max3, max4 = \
            s0 == h, s1 == h, s2 == h, s3 == h, s4 == h
        row_cur = buckets[curf]
        row_next = buckets[curf + 2]
        sh_blank = 4 * blank
        for q, sh_q, d, key in MOVES[blank]:
            if q == prev:
                continue
            t = (state >> sh_q) & 15
            ns = state ^ ((t << sh_blank) | (t << sh_q))
            if closed.get(ns, 999) <= ng:
                continue
            inc = False
            if max0:
                sh, m, tab, deltas = info0[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max1:
                sh, m, tab, deltas = info1[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max2:
                sh, m, tab, deltas = info2[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max3:
                sh, m, tab, deltas = info3[t]
                i = (packed >> sh) & m
                if tab[i + deltas[key]] > tab[i]:
                    inc = True
            if not inc and max4:
                fsh, gradrow, tr_name, weight = info555[t]
                idx = (packed5 >> fsh) & 1048575
                dir_c = dirc[tr_name][key]
                if dir_c > 0:
                    gb = gradrow[dir_c + 4]
                    if (gb[idx >> 3] >> (idx & 7)) & 1:
                        inc = True
                else:
                    gb = gradrow[4 - dir_c]
                    j = idx + dir_c * weight
                    if not (gb[j >> 3] >> (j & 7)) & 1:
                        inc = True
            if inc:
                if curf + 2 >= best:
                    continue
                closed[ns] = ng
                if ns == goal:
                    best = ng
                    continue
                stack2 = row_next[ng]
                if not stack2:
                    touched.append((curf + 2, ng))
                stack2.append((ns, q, blank, ng, packed, s0, s1, s2, s3,
                               packed5, s4, t, q, blank, hp1))
            else:
                closed[ns] = ng
                if ns == goal:
                    best = ng
                    continue
                stack2 = row_cur[ng]
                if not stack2:
                    touched.append((curf, ng))
                stack2.append((ns, q, blank, ng, packed, s0, s1, s2, s3,
                               packed5, s4, t, q, blank, hm1))
                if ng > curg:
                    curg = ng
    return best, exp


# --------------------------------------------------------------------------
# Driver: pick a mode from root difficulty, upgrade on budget overflow
# --------------------------------------------------------------------------

def solve_boards(boards):
    answers = [0] * len(boards)
    todo = []
    for idx, board in enumerate(boards):
        if _pack_state(board)[0] == GOAL_STATE:
            answers[idx] = 0
        else:
            todo.append(idx)
    if not todo:
        return answers
    hs = [_mdlc(boards[i]) for i in todo]
    avg_h = sum(hs) / len(hs)
    if avg_h <= 20.5:
        mode = 2
    elif avg_h < 25.5:
        mode = 4
    else:
        mode = 5
    tables = Tables()
    buckets = [[[] for _ in range(96)] for _ in range(160)]
    pset = None
    p555 = None
    roots5 = {}
    budgets = {2: 150000, 4: 700000, 5: 1 << 62}
    for idx in todo:
        board = boards[idx]
        while True:
            if mode == 2:
                if pset is None or pset.names != ['block', 'shift']:
                    pset = PartitionSet(['block', 'shift'], tables)
                touched = []
                result = solve2(board, pset, buckets, touched, budgets[2])
            elif mode == 4:
                if pset is None or len(pset.names) != 4:
                    pset = PartitionSet(['block', 'row', 'col', 'shift'],
                                        tables)
                touched = []
                result = solve4(board, pset, buckets, touched, budgets[4])
            else:
                if pset is None or len(pset.names) != 4:
                    pset = PartitionSet(['block', 'row', 'col', 'shift'],
                                        tables)
                if p555 is None:
                    p555 = P555()
                    for j in todo:
                        roots5[j] = p555.root(boards[j])
                    p555.drop_levels()
                touched = []
                result = solve5(board, pset, p555, roots5[idx],
                                buckets, touched, budgets[5])
            for f, g in touched:
                buckets[f][g].clear()
            if result is not None:
                answers[idx] = result[0]
                break
            mode = 4 if mode == 2 else 5
    return answers


def main():
    nums = [int(x) for x in sys.stdin.buffer.read().split()]
    boards = [tuple(nums[i:i + 16]) for i in range(0, len(nums) - 15, 16)]
    answers = solve_boards(boards)
    sys.stdout.write(''.join('%d\n' % a for a in answers))


if __name__ == '__main__':
    main()
