"""Quasi-static flooding of a voxelised cave with trapped-air pockets.

Water enters through a source (cave mouth) at a volumetric rate Q. Because the
filling is slow compared with the flow inside, the free surface is treated as
quasi-static ("fill and spill"):

  * every air cell gets a spill level e = min over paths from the source of the
    highest cell centre along the path (a minimax / priority-flood distance);
    water reaches a cell once the basin level reaches e
  * cells are wetted in order of (e, z): low basins fill bottom-up, then spill
  * air can only escape through air connected to the opening; air cut off by
    water becomes a trapped pocket and is never wetted
  * water stops rising when the level reaches the spill height of the mouth
    (it then flows back out)

Assumptions: incompressible pockets (Boyle compression ignored), no seepage
through the rock, instantaneous redistribution of the free surface.
"""
import heapq

import numpy as np

_N6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def neighbours(mask):
    """Compressed 6-neighbour table for the True cells of mask: (cells_flat, nb (n,6) or -1)."""
    sh = mask.shape
    flat = np.flatnonzero(mask)
    cmap = np.full(mask.size, -1, dtype=np.int64)
    cmap[flat] = np.arange(flat.size)
    ijk = np.stack(np.unravel_index(flat, sh), axis=1)
    nb = np.full((flat.size, 6), -1, dtype=np.int64)
    for k, d in enumerate(_N6):
        q = ijk + d
        ok = np.all((q >= 0) & (q < sh), axis=1)
        nb[ok, k] = cmap[np.ravel_multi_index(q[ok].T, sh)]
    return flat, nb, ijk


def reachable(nb, allowed, seeds):
    """Boolean mask of compressed cells reachable from seeds through allowed cells."""
    seen = np.zeros(nb.shape[0], dtype=bool)
    front = np.asarray(seeds, dtype=np.int64)
    front = front[allowed[front]]
    seen[front] = True
    while front.size:
        cand = nb[front].ravel()
        cand = cand[cand >= 0]
        cand = np.unique(cand)
        cand = cand[allowed[cand] & ~seen[cand]]
        seen[cand] = True
        front = cand
    return seen


def bfs_distance(nb, seeds, h):
    """Path distance (m) through the cell graph from seed cells (6-connected)."""
    dist = np.full(nb.shape[0], np.inf)
    front = np.unique(np.asarray(seeds, dtype=np.int64))
    dist[front] = 0.0
    d = 0
    while front.size:
        d += 1
        cand = nb[front].ravel()
        cand = np.unique(cand[cand >= 0])
        cand = cand[~np.isfinite(dist[cand])]
        dist[cand] = d * h
        front = cand
    return dist


def spill_levels(nb, z, sources):
    """Minimax path elevation from sources (priority flood)."""
    n = nb.shape[0]
    e = np.full(n, np.inf)
    heap = []
    for s in sources:
        e[s] = z[s]
        heap.append((z[s], int(s)))
    heapq.heapify(heap)
    done = np.zeros(n, dtype=bool)
    nbl = nb.tolist()
    zl = z.tolist()
    while heap:
        lev, c = heapq.heappop(heap)
        # pops come out in increasing level, so a cell is never pushed twice
        done[c] = True
        for m in nbl[c]:
            if m < 0 or done[m]:
                continue
            v = lev if lev > zl[m] else zl[m]
            if v < e[m]:
                e[m] = v
                heapq.heappush(heap, (v, m))
    return e


class Flood:
    def __init__(self, air, h, opening_mask, source_mask=None, max_level=None, trap_air=True):
        """max_level: highest water level (m, grid frame). Default: the mouth
        lip (lowest opening cell), i.e. water poured in until it flows back out.
        Pass the top of the opening for an outside flood that submerges the mouth.
        trap_air=False: the rock vents (fissures), so air never gets trapped."""
        self.trap_air = trap_air
        self.shape = air.shape
        self.h = h
        self.flat, self.nb, ijk = neighbours(air)
        self.z = (ijk[:, 2] + 0.5) * h
        op = opening_mask.ravel()[self.flat]
        src = (source_mask if source_mask is not None else opening_mask).ravel()[self.flat]
        self.opening = np.flatnonzero(op)
        sources = np.flatnonzero(src)
        # water enters at the lowest cells of the source region
        zs = self.z[sources]
        sources = sources[zs <= zs.min() + h]
        self.e = spill_levels(self.nb, self.z, sources)
        lip = float(self.z[self.opening].min()) + 0.5 * h  # mouth lip
        self.spill = lip if max_level is None else float(max_level)
        key = np.lexsort((self.z, self.e))
        self.order = key[self.e[key] <= self.spill]
        self.wet = np.zeros(self.flat.size, dtype=bool)
        self.trapped = np.zeros(self.flat.size, dtype=bool)
        self.ptr = 0
        self.volume = 0.0
        self.full = False
        self.capacity = self.order.size * h ** 3  # water volume if nothing is trapped

    @property
    def cell_volume(self):
        return self.h ** 3

    def fill_to(self, volume):
        """Advance until `volume` m3 of water is inside (or the cave spills).

        Cells are wetted layer by layer (equal spill level and height). Before
        each layer, free air that has lost its path to the opening is marked
        as trapped, so pockets are detected the moment the water seals them."""
        target = int(volume / self.cell_volume)
        n_wet = int(self.wet.sum())
        while n_wet < target and not self.full:
            if self.ptr >= self.order.size:
                self.full = True
                break
            c0 = self.order[self.ptr]
            key = (self.e[c0], self.z[c0])
            end = self.ptr
            while end < self.order.size and (self.e[self.order[end]], self.z[self.order[end]]) == key:
                end += 1
            if self.trap_air:
                free_air = ~self.wet & ~self.trapped
                ok = reachable(self.nb, free_air, self.opening)
                self.trapped |= free_air & ~ok
            layer = self.order[self.ptr:end]
            layer = layer[~self.trapped[layer] & ~self.wet[layer]]
            room = target - n_wet
            if layer.size > room:  # partial layer: stop exactly at the volume
                self.wet[layer[:room]] = True
                n_wet += room
                self.level = float(key[1]) + 0.5 * self.h  # water surface
                break
            self.wet[layer] = True
            n_wet += layer.size
            self.ptr = end
            self.level = float(key[1]) + 0.5 * self.h  # water surface
        self.volume = n_wet * self.cell_volume
        return self.state()

    def state(self):
        wet = np.zeros(self.shape, dtype=bool)
        wet.ravel()[self.flat[self.wet]] = True
        trapped = np.zeros(self.shape, dtype=bool)
        trapped.ravel()[self.flat[self.trapped]] = True
        level = getattr(self, "level", float("nan"))
        return {"wet": wet, "trapped": trapped, "volume": self.volume,
                "trapped_volume": float(self.trapped.sum()) * self.cell_volume,
                "level": level, "full": self.full}
