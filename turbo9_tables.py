"""The job table in the order turbo9.cu wants it. B: 512 x 512 int8 (inner term, column)."""
import numpy as np


def tables(B):
    B = np.asarray(B, dtype=np.int8).reshape(512, 512)
    lane = np.arange(32); g, t = lane >> 2, lane & 3
    ni = np.arange(16)
    # column behind place j (0..7) of n-group ni in a slice, so that a lane's 16 output bytes are neighbours
    col = lambda ni, j: (ni >> 3) * 64 + (j >> 1) * 16 + (ni & 7) * 2 + (j & 1)
    B9 = np.zeros((4, 16, 8, 32, 4, 4), dtype=np.int8)       # slice, step, pair, lane, word, byte
    for sl in range(4):
        for k in range(16):
            for np_ in range(8):
                for h in range(2):
                    c = sl * 128 + col(2 * np_ + h, g)
                    first = 8 * (4 * k + t)
                    for half in range(2):
                        for b in range(4):
                            B9[sl, k, np_, :, 2 * h + half, b] = B[first + 4 * half + b, c]
    start = -64 * B.astype(np.int32).sum(axis=0)
    C9 = np.stack([[start[sl * 128 + col(n, np.arange(8))] for n in ni] for sl in range(4)]).astype(np.int32)
    return B9.tobytes(), C9.tobytes()
