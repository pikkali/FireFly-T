from collections import deque
import random
import numpy as np


class WorkloadBalancingSimulator:
    """
    Cycle-accurate architectural simulator for FireFly-T's sparse decoder and
    bank-conflict-free workload balancing mechanism (Paper Sections 5.2 - 5.4).
    """

    def __init__(
        self,
        fh: int,
        fw: int,
        kh: int,
        kw: int,
        ci: int,
        bank: int,
        parallel: int,
        length: int,
        worker: int,
        mux: int,
        fifo: int,
        sparsity: float,
        pattern: str = "element-wise",
    ):
        assert fw % parallel == 0 and ci % length == 0 and ci % bank == 0, (
            "fw must be divisible by parallel, and ci must be divisible by both bank and length"
        )
        self.fh = fh
        self.fw = fw
        self.kh = kh
        self.kw = kw
        self.ci = ci
        self.bank = bank
        self.parallel = parallel
        self.length = length
        self.worker = worker
        self.mux = mux
        self.fifo = fifo
        self.sparsity = sparsity
        self.pattern = pattern
        self.sparse_matrix = self.generate_sparse_matrix()

    def generate_sparse_matrix(self) -> np.ndarray:
        fh, fw, ci, s = self.fh, self.fw, self.ci, self.sparsity
        if self.pattern == "element-wise":
            return np.random.choice([0, 1], size=(fh, fw, ci), p=[s, 1.0 - s])
        if self.pattern == "channel-wise":
            mask = np.random.choice([0, 1], size=(ci,), p=[s, 1.0 - s])
            return np.tile(mask[None, None, :], (fh, fw, 1))
        if self.pattern == "pixel-wise":
            mask = np.random.choice([0, 1], size=(fh, fw), p=[s, 1.0 - s])
            return np.tile(mask[:, :, None], (1, 1, ci))
        if self.pattern == "block-wise":
            block_size = 4
            bh = (fh + block_size - 1) // block_size
            bw = (fw + block_size - 1) // block_size
            mask_low = np.random.choice([0, 1], size=(bh, bw), p=[s, 1.0 - s])
            mask = mask_low.repeat(block_size, axis=0).repeat(block_size, axis=1)[:fh, :fw]
            return np.tile(mask[:, :, None], (1, 1, ci))
        raise ValueError(f"Unknown sparsity pattern: {self.pattern}")

    def is_valid_position(self, h: int, w: int) -> bool:
        return 0 <= h < self.fh and 0 <= w < self.fw

    def generate_tile_matrix(self, tile: int):
        """Build tiled kernel windows shaped [fh][fw // parallel][parallel][kh*kw*ci//tile, tile]."""
        matrix = [
            [[[] for _ in range(self.parallel)] for _ in range(self.fw // self.parallel)]
            for _ in range(self.fh)
        ]
        for fh in range(self.fh):
            for fw in range(self.fw):
                blocks = [
                    self.sparse_matrix[h, w].reshape(-1, tile)
                    if self.is_valid_position(h, w)
                    else np.zeros((self.ci // tile, tile), dtype=int)
                    for kh in range(self.kh)
                    for kw in range(self.kw)
                    for h, w in [(fh + kh - self.kh // 2, fw + kw - self.kw // 2)]
                ]
                matrix[fh][fw // self.parallel][fw % self.parallel] = np.concatenate(blocks, axis=0)
        return matrix

    def simulate_crossbar(self, conflict: bool = True) -> int:
        """Simulate crossbar-based sparse weight fetching with optional bank conflicts."""
        cycles = 0
        matrix = self.generate_tile_matrix(self.length)
        vectors = np.zeros((self.parallel, self.length), dtype=int)
        consume = np.ones(self.parallel, dtype=int)
        idx = np.zeros(self.parallel, dtype=int)
        fh = np.zeros(self.parallel, dtype=int)
        fw = np.zeros(self.parallel, dtype=int)
        num_tiles = self.kh * self.kw * self.ci // self.length

        while np.any(fh < self.fh):
            used_banks = set()
            for p in range(self.parallel):
                if fh[p] >= self.fh:
                    continue
                if consume[p] != idx[p]:
                    if not conflict or all(x % self.bank != idx[p] % self.bank for x in used_banks):
                        used_banks.add(idx[p])
                        vectors[p] = matrix[fh[p]][fw[p]][p][idx[p]]
                        consume[p] = idx[p]
                    elif any(x == idx[p] for x in used_banks):
                        vectors[p] = matrix[fh[p]][fw[p]][p][idx[p]]
                        consume[p] = idx[p]

                if consume[p] == idx[p]:
                    nonzero = np.nonzero(vectors[p])[0]
                    sel = nonzero[: min(self.mux, nonzero.size)]
                    vectors[p][sel] = 0
                    if np.all(vectors[p] == 0):
                        idx[p] += 1
                        if idx[p] >= num_tiles:
                            idx[p] = 0
                            fw[p] += 1
                            consume[p] = 1
                            if fw[p] >= self.fw // self.parallel:
                                fw[p] = 0
                                fh[p] += 1
            cycles += 1
        return cycles

    def simulate_dispatch(self) -> int:
        """Simulate FireFly-T's bank-conflict-free workload dispatch with per-worker FIFOs."""
        cycles = 0
        tile = self.bank * self.length
        matrix = self.generate_tile_matrix(tile)
        vectors = np.zeros((self.parallel, self.worker, tile), dtype=int)
        consume = np.ones(self.parallel, dtype=int)
        fifo = [[deque(maxlen=self.fifo) for _ in range(self.worker)] for _ in range(self.parallel)]
        num_tiles = self.kh * self.kw * self.ci // tile

        for fh in range(self.fh):
            for fw in range(self.fw // self.parallel):
                idx = 0
                while idx < num_tiles:
                    for p in range(self.parallel):
                        if consume[p] != idx:
                            for w in random.sample(range(self.worker), self.worker):
                                if len(fifo[p][w]) < self.fifo:
                                    fifo[p][w].append(matrix[fh][fw][p][idx])
                                    consume[p] = idx
                                    break
                        for w in range(self.worker):
                            if len(fifo[p][w]) > 0 and np.all(vectors[p][w] == 0):
                                vectors[p][w] = fifo[p][w].popleft()
                            if np.any(vectors[p][w] != 0):
                                nonzero = np.nonzero(vectors[p][w])[0]
                                sel = nonzero[: min(self.mux, nonzero.size)]
                                vectors[p][w][sel] = 0
                    if np.all(consume == idx):
                        idx += 1
                    cycles += 1
        return cycles

    def simulate_dispatch_spatial(self) -> int:
        """Simulate FireFly-T dispatch with independent per-pixel spatial progression (Ours-Spatial)."""
        cycles = 0
        tile = self.bank * self.length
        matrix = self.generate_tile_matrix(tile)
        vectors = np.zeros((self.parallel, self.worker, tile), dtype=int)
        consume = np.ones(self.parallel, dtype=int)
        fifo = [[deque(maxlen=self.fifo) for _ in range(self.worker)] for _ in range(self.parallel)]
        idx = np.zeros(self.parallel, dtype=int)
        fh = np.zeros(self.parallel, dtype=int)
        fw = np.zeros(self.parallel, dtype=int)
        num_tiles = self.kh * self.kw * self.ci // tile

        while np.any(fh < self.fh):
            for p in range(self.parallel):
                if fh[p] >= self.fh:
                    continue
                if consume[p] != idx[p]:
                    for w in random.sample(range(self.worker), self.worker):
                        if len(fifo[p][w]) < self.fifo:
                            fifo[p][w].append(matrix[fh[p]][fw[p]][p][idx[p]])
                            consume[p] = idx[p]
                            break
                for w in range(self.worker):
                    if len(fifo[p][w]) > 0 and np.all(vectors[p][w] == 0):
                        vectors[p][w] = fifo[p][w].popleft()
                    if np.any(vectors[p][w] != 0):
                        nonzero = np.nonzero(vectors[p][w])[0]
                        sel = nonzero[: min(self.mux, nonzero.size)]
                        vectors[p][w][sel] = 0
                if consume[p] == idx[p]:
                    idx[p] += 1
                    if idx[p] >= num_tiles:
                        idx[p] = 0
                        fw[p] += 1
                        consume[p] = 1
                        if fw[p] >= self.fw // self.parallel:
                            fw[p] = 0
                            fh[p] += 1
            cycles += 1
        return cycles

    def simulate_dense(self) -> int:
        """Theoretical dense cycle count without sparsity exploitation."""
        return self.fh * (self.fw // self.parallel) * self.kh * self.kw * (self.ci // (self.bank * self.length))

    def simulate_theoretical(self) -> int:
        """Ideal conflict-free sparse lower bound (1 cycle per non-zero spike, min 1 per tile)."""
        matrix = self.generate_tile_matrix(self.bank * self.length)
        cycles = [0 for _ in range(self.parallel)]
        for fh in range(self.fh):
            for fw in range(self.fw // self.parallel):
                for p in range(self.parallel):
                    for block in matrix[fh][fw][p]:
                        nz = int(np.count_nonzero(block))
                        cycles[p] += max(1, nz)
        return max(cycles)
