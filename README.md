# maze-looped-transformer

Side project inspired by *Looped Weight-Space Programming* (MBZUAI 2026). You can get Claude to hand-write the weights of a tiny looped transformer so it solves mazes up to 30×30, yet training the exact same model from random weights gets **0%**.

I wanted to see why training fails, and whether sparse attention fixes it.

## What happened

- **Hand-written weights work (`handwrite.py`):** dual BFS waves from start and goal, 100% up to 30×30 (1,800 loops).
- **Normal training gets 0%:** attention never learns to look at neighbouring pixels.
- **Sparse attention doesn't fix it:** `sparsemax`, `1.5-entmax`, and `top-k` all still get 0%. Even after fixing the other bottlenecks below, sparsity actually makes things worse because hard zeros kill early neighbour gradients and make local heads brittle over loops.
- **Notable details:**
  1. **Input drift:** positions and maze walls embedded once at loop 0 get blurry over hundreds of loops. Feeding them in fresh every loop fixes hand-written fine-tuning and jumps neighbour-masked `12×12` from 47% to 97%.
  2. **Pre-LN norm growth:** `|x|` grows linearly with loop count, so models break on bigger grids. Post-LN turns it into a fixed point: **100% on 5×5, 8×8, 12×12, and 20×20 zero-shot (800 loops)**.
  3. **Coordinates:** learning `-(dist²)` from raw `(r, c, r²+c²)` is a dead end from random init. Swapping in a learnable distance decay (starting at 0 = global) or **2D RoPE** lets completely unmasked `softmax` models grow neighbour heads on their own and hit **84–94%** on 5×5.

## Numbers

| Run | `5×5` | `6×6` / `8×8` | `12×12` | `20×20` |
|---|---|---|---|---|
| `handwrite.py` (no training) | 100% | — | 100% | 100% (30×30: 100%) |
| `softmax` / `sparsemax` / `topk` (baseline) | 0% | — | 0% | — |
| `nbr` (neighbours-only mask, pre-LN) | 63/64 | 61/64 (`8×8`) | 30/64 | 0/16 |
| `nbr` + `--fresh_in` | 64/64 | 64/64 (`8×8`) | 62/64 | 9/16 (30×30: 1/8) |
| `nbr` + `--fresh_in --post_norm` | **64/64** | **64/64** (`8×8`) | **64/64** | **16/16** |
| `decay + softmax` (`max_n=6`, unmasked) | **60/64** | 53/64 (`6×6`), 11/64 (`8×8`) | 0/32 | — |
| `rope2d + softmax` (`max_n=6`, unmasked) | **54/64** | 40/64 (`6×6`), 10/64 (`8×8`) | 0/32 | — |
| `rope2d + entmax` (`max_n=6`, unmasked) | 34/64 | 19/64 (`6×6`), 4/64 (`8×8`) | 0/32 | — |
| `rope2d + sparsemax` (`max_n=6`, unmasked) | 6/64 | 4/64 (`6×6`), 1/64 (`8×8`) | 0/32 | — |

![dead-end filling on 8x8](nbr_frames_n8.png)

*Per-loop predictions on an 8×8 maze (start and goal are picked at random cells). First panel: black = walls, purple = off-path corridors, cream = true shortest path. Remaining panels (walls hidden as white): dark purple = 0 (off path), teal = 0.5 (unsure), yellow = 1 (on path). You can watch dead-end tips turn purple by loop 4–8 and eat backward along every dead branch until only the shortest path is left.*
   