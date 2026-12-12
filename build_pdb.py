"""Builds the pattern-database line at the bottom of main.py (main.py never runs this).

Additive disjoint pattern databases over the tile groups {1 2 3 4},
{5 6 9 10}, {7 8 11 12} and {13 14 15}.

For a group of k tiles the abstract state is the cells of its tiles plus the
blank's cell. A move of the blank onto one of the group's tiles costs 1 (that
tile moves); onto any other cell it costs 0. A 0-1 BFS from the goal gives, for
every placement of the group's tiles, the fewest moves of the group's own tiles
that bring them home, minimised over the blank's cell. The groups are disjoint
and each counts only its own tiles' moves, so the sum over the groups never
exceeds the true distance.

The index of a placement is sum(cell(tile_i) * 16**i), i the tile's slot in its
group: a sparse table of 16**k entries, groups laid end to end (offsets 0,
65536, 131072, 196608). Entries that put two tiles on one cell hold 0.

Each entry stores (pattern cost - Manhattan distance of the group's tiles) / 2,
which is always a whole number from 0 to 4, as the byte 48 + value (the digits
"0" to "4"), so the table is plain text in a bytes literal.

usage: python3 build_pdb.py           rewrite the PDB line of main.py
       python3 build_pdb.py --check   rebuild and compare with main.py's line
"""
import os
import sys
from collections import deque

GROUPS = ((1, 2, 3, 4), (5, 6, 9, 10), (7, 8, 11, 12), (13, 14, 15))
MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
PREFIX = 'PDB = b"'

NEIGH = []
for _p in range(16):
    _r, _c = divmod(_p, 4)
    NEIGH.append([q for q, ok in ((_p - 4, _r > 0), (_p + 4, _r < 3),
                                  (_p - 1, _c > 0), (_p + 1, _c < 3)) if ok])


def build(group):
    k = len(group)
    size = 16 ** k
    shift = 4 * k
    unseen = 255
    dist = bytearray([unseen]) * (size * 16)
    home = sum((t - 1) << (4 * i) for i, t in enumerate(group))
    start = home | (15 << shift)
    dist[start] = 0
    queue = deque([start])
    while queue:
        st = queue.popleft()
        d = dist[st]
        idx = st & (size - 1)
        blank = st >> shift
        cells = [(idx >> (4 * i)) & 15 for i in range(k)]
        for n in NEIGH[blank]:
            if n in cells:  # the group's tile on n slides onto the blank: cost 1
                i = cells.index(n)
                ns = (idx + ((blank - n) << (4 * i))) | (n << shift)
                if d + 1 < dist[ns]:
                    dist[ns] = d + 1
                    queue.append(ns)
            else:  # some other tile moves: free
                ns = idx | (n << shift)
                if d < dist[ns]:
                    dist[ns] = d
                    queue.appendleft(ns)
    table = bytearray(size)
    for idx in range(size):
        cells = [(idx >> (4 * i)) & 15 for i in range(k)]
        if len(set(cells)) < k:
            continue
        cost = min(dist[idx | (b << shift)] for b in range(16) if b not in cells)
        md = sum(abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4)
                 for p, t in zip(cells, group))
        extra = cost - md
        assert cost < unseen and extra >= 0 and extra % 2 == 0 and extra <= 8
        table[idx] = extra // 2
    return table


def line():
    data = b"".join(bytes(48 + v for v in build(g)) for g in GROUPS)
    return PREFIX + data.decode("ascii") + '"\n'


def main():
    want = line()
    with open(MAIN) as fh:
        lines = fh.readlines()
    at = [i for i, s in enumerate(lines) if s.startswith(PREFIX)]
    assert len(at) == 1, "main.py needs exactly one PDB line"
    if "--check" in sys.argv:
        same = lines[at[0]] == want
        print("main.py PDB line matches a fresh build" if same else "MISMATCH")
        sys.exit(0 if same else 1)
    lines[at[0]] = want
    with open(MAIN, "w") as fh:
        fh.writelines(lines)
    print("wrote %d table bytes into main.py" % (len(want) - len(PREFIX) - 2))


if __name__ == "__main__":
    main()
