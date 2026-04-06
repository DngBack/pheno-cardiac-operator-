"""
Aliev-Panfilov 2D cardiac EP simulator.

Generates synthetic training data for PhenoPINO when real openCARP data
is unavailable.  Produces tensors of shape (2, T, H, W) saved as .pt files
in the expected format for data_constructor_openCARP.py.

Scenarios
---------
  planar       : planar wave initiated from left edge
  centrifugal  : point-source wave from center
  spiral       : S1-S2 protocol (planar + perpendicular line stimulus)
  chaotic      : multi-spiral chaos (multiple point stimuli)

Usage
-----
python scripts/simulate_ap.py \
    --scenario planar centrifugal spiral chaotic \
    --grid 101 \
    --frames 200 \
    --dt_save_ms 5.0 \
    --out_dir data/raw
"""

import argparse
import os
import numpy as np
import torch
from pathlib import Path


# ---------------------------------------------------------------------------
# Aliev-Panfilov parameters (default from base paper)
# ---------------------------------------------------------------------------

AP_PARAMS = dict(
    D     = 0.55,   # diffusion coefficient (cm² / AU)
    k     = 8.0,
    a     = 0.15,
    eps   = 0.002,
    mu1   = 0.2,
    mu2   = 0.3,
    b     = 0.15,
    t_scale = 12.9,  # ms per AU
)


# ---------------------------------------------------------------------------
# Numerical integration utilities
# ---------------------------------------------------------------------------

def laplacian_periodic(V: np.ndarray, dx: float) -> np.ndarray:
    """5-point Laplacian with periodic boundary conditions."""
    lap = (
        np.roll(V, -1, axis=0) + np.roll(V, 1, axis=0)
        + np.roll(V, -1, axis=1) + np.roll(V, 1, axis=1)
        - 4 * V
    ) / dx ** 2
    return lap


def laplacian_neumann(V: np.ndarray, dx: float) -> np.ndarray:
    """5-point Laplacian with Neumann (no-flux) boundary conditions."""
    V_padded = np.pad(V, 1, mode="edge")
    lap = (
        V_padded[2:,  1:-1] + V_padded[:-2, 1:-1]
        + V_padded[1:-1, 2:] + V_padded[1:-1, :-2]
        - 4 * V
    ) / dx ** 2
    return lap


def ap_rhs(V, W, params, dx):
    """
    Right-hand side of the AP model.

    Returns:
        dV/dt : [H, W]
        dW/dt : [H, W]
    """
    D, k, a, eps, mu1, mu2, b = (
        params["D"], params["k"], params["a"], params["eps"],
        params["mu1"], params["mu2"], params["b"],
    )

    lap_V = laplacian_neumann(V, dx)

    dVdt = D * lap_V - k * V * (V - a) * (V - 1.0) - V * W
    dWdt = (eps + mu1 * W / (V + mu2)) * (-W - k * V * (V - b - 1.0))

    return dVdt, dWdt


def rk4_step(V, W, dt, params, dx):
    """One RK4 integration step."""
    k1V, k1W = ap_rhs(V, W, params, dx)
    k2V, k2W = ap_rhs(V + 0.5 * dt * k1V, W + 0.5 * dt * k1W, params, dx)
    k3V, k3W = ap_rhs(V + 0.5 * dt * k2V, W + 0.5 * dt * k2W, params, dx)
    k4V, k4W = ap_rhs(V + dt * k3V, W + dt * k3W, params, dx)

    V_new = V + dt / 6.0 * (k1V + 2 * k2V + 2 * k3V + k4V)
    W_new = W + dt / 6.0 * (k1W + 2 * k2W + 2 * k3W + k4W)
    return V_new, W_new


# ---------------------------------------------------------------------------
# Initial conditions for each scenario
# ---------------------------------------------------------------------------

def init_planar(H: int, W: int) -> tuple:
    """Stimulate left 3 columns → planar wave propagating rightward."""
    V = np.zeros((H, W), dtype=np.float32)
    W_ = np.zeros((H, W), dtype=np.float32)
    V[:, :3] = 0.9
    return V, W_


def init_centrifugal(H: int, W: int, radius: int = 5) -> tuple:
    """Central disk stimulus → centrifugal/annular wave."""
    V = np.zeros((H, W), dtype=np.float32)
    W_ = np.zeros((H, W), dtype=np.float32)
    cy, cx = H // 2, W // 2
    y_idx, x_idx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    disk = (y_idx - cy) ** 2 + (x_idx - cx) ** 2 <= radius ** 2
    V[disk] = 0.9
    return V, W_


def init_spiral(H: int, W: int) -> tuple:
    """
    S1-S2 protocol to initiate a spiral wave.
    S1: planar wave; S2: vertical strip stimulus on lower half after S1 crosses midline.
    We bake the S2 into the ICs by placing both stimuli simultaneously at t=0.
    """
    V = np.zeros((H, W), dtype=np.float32)
    W_ = np.zeros((H, W), dtype=np.float32)

    # S1: horizontal strip at top third
    V[:H // 3, :] = 0.9

    # S2: vertical strip on right half (lower portion) → breaks wavefront
    V[H // 2:, W // 2:W // 2 + 3] = 0.9

    return V, W_


def init_chaotic(H: int, W: int) -> tuple:
    """Multiple point stimuli to trigger spatiotemporal chaos."""
    V = np.zeros((H, W), dtype=np.float32)
    W_ = np.zeros((H, W), dtype=np.float32)

    centers = [
        (H // 4, W // 4),
        (3 * H // 4, W // 4),
        (H // 4, 3 * W // 4),
        (3 * H // 4, 3 * W // 4),
        (H // 2, W // 2),
    ]
    y_idx, x_idx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    for cy, cx in centers:
        disk = (y_idx - cy) ** 2 + (x_idx - cx) ** 2 <= 4 ** 2
        V[disk] = 0.9
        W_[disk] = 0.05 * np.random.rand(*V.shape)[disk]

    return V, W_


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

INIT_FNS = {
    "planar": init_planar,
    "centrifugal": init_centrifugal,
    "spiral": init_spiral,
    "chaotic": init_chaotic,
}


def apply_stimulus(V: np.ndarray, scenario: str, H: int, W: int, stim_val: float = 0.9) -> np.ndarray:
    """Apply a re-stimulation pulse matching the scenario type."""
    if scenario == "planar":
        V[:, :3] = stim_val
    elif scenario == "centrifugal":
        cy, cx = H // 2, W // 2
        y_idx, x_idx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        disk = (y_idx - cy) ** 2 + (x_idx - cx) ** 2 <= 5 ** 2
        V[disk] = stim_val
    elif scenario == "spiral":
        # S1 restimulation on top strip
        V[:H // 4, :] = stim_val
    elif scenario == "chaotic":
        # Scattered multi-point stimulation (perturbs ongoing chaos)
        centers = [(H // 4, W // 4), (3 * H // 4, 3 * W // 4)]
        y_idx, x_idx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        for cy, cx in centers:
            disk = (y_idx - cy) ** 2 + (x_idx - cx) ** 2 <= 3 ** 2
            V[disk] = stim_val
    return V


def simulate(
    scenario: str,
    grid: int = 101,
    n_frames: int = 200,
    dt_save_ms: float = 5.0,
    conmul: float = 1.0,
    params: dict = None,
    sim_substeps: int = 50,
    bcl_ms: float = 300.0,
) -> torch.Tensor:
    """
    Run AP simulation with periodic pacing and return tensor (2, T, H, W).

    Args:
        scenario    : one of 'planar', 'centrifugal', 'spiral', 'chaotic'
        grid        : spatial grid size (grid × grid)
        n_frames    : number of saved frames
        dt_save_ms  : temporal resolution of saved frames in ms
        conmul      : conductivity multiplier applied to D
        params      : AP model parameters dict (defaults to AP_PARAMS)
        sim_substeps: number of simulation steps between each saved frame
        bcl_ms      : basic cycle length in ms (pacing interval)

    Returns:
        tensor : (2, n_frames, grid, grid) float32
    """
    if params is None:
        params = dict(AP_PARAMS)

    params = dict(params)
    params["D"] = params["D"] * conmul

    H = W = grid
    dx = 10.0 / (grid - 1)  # cm per grid cell (10cm domain)

    dt_save_au = dt_save_ms / params["t_scale"]
    dt_sim = dt_save_au / sim_substeps                # AU per simulation step

    # Stability check
    max_dt = 0.9 * dx ** 2 / (4 * params["D"] + 1e-8)
    if dt_sim > max_dt:
        print(f"[warn] dt_sim={dt_sim:.5f} exceeds stability limit {max_dt:.5f}; reducing substeps")
        sim_substeps = int(np.ceil(dt_save_au / max_dt)) + 1
        dt_sim = dt_save_au / sim_substeps
        print(f"       New dt_sim={dt_sim:.5f}, substeps={sim_substeps}")

    init_fn = INIT_FNS.get(scenario)
    if init_fn is None:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from {list(INIT_FNS)}")

    V, W_ = init_fn(H, W)
    frames_V = []
    frames_W = []

    # Compute pacing interval in frames
    bcl_frames = max(1, int(round(bcl_ms / dt_save_ms)))
    stim_duration_frames = max(1, int(round(5.0 / dt_save_ms)))  # 5ms stim duration

    print(f"Simulating '{scenario}' | grid={grid}×{grid} | {n_frames} frames "
          f"| dt_save={dt_save_ms}ms | D={params['D']:.3f} | BCL={bcl_ms}ms ({bcl_frames} frames)")

    for frame_idx in range(n_frames):
        # Periodic re-stimulation
        if frame_idx > 0 and frame_idx % bcl_frames < stim_duration_frames:
            V = apply_stimulus(V, scenario, H, W)

        frames_V.append(V.copy())
        frames_W.append(W_.copy())

        # Integrate sim_substeps steps between saves
        for _ in range(sim_substeps):
            V, W_ = rk4_step(V, W_, dt_sim, params, dx)
            V = np.clip(V, -0.5, 2.0)
            W_ = np.clip(W_, -0.5, 5.0)

        if (frame_idx + 1) % 50 == 0:
            print(f"  frame {frame_idx + 1}/{n_frames} | V=[{V.min():.3f},{V.max():.3f}]")

    V_arr = np.stack(frames_V, axis=0)    # (T, H, W)
    W_arr = np.stack(frames_W, axis=0)

    data = np.stack([V_arr, W_arr], axis=0)  # (2, T, H, W)
    return torch.tensor(data, dtype=torch.float32)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Aliev-Panfilov 2D simulator")
    parser.add_argument("--scenario", nargs="+",
                        default=["planar", "centrifugal", "spiral", "chaotic"],
                        choices=list(INIT_FNS.keys()),
                        help="Scenarios to simulate")
    parser.add_argument("--grid", type=int, default=101, help="Grid size (N×N)")
    parser.add_argument("--frames", type=int, default=200, help="Saved frames")
    parser.add_argument("--dt_save_ms", type=float, default=5.0,
                        help="ms between saved frames")
    parser.add_argument("--conmul", type=float, default=1.0,
                        help="Conductivity multiplier")
    parser.add_argument("--substeps", type=int, default=50,
                        help="Simulation steps per saved frame")
    parser.add_argument("--bcl_ms", type=float, default=300.0,
                        help="Basic cycle length in ms (pacing interval)")
    parser.add_argument("--out_dir", type=str, default="data/raw",
                        help="Output directory for raw tensor files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_scale = AP_PARAMS["t_scale"]
    t_res_ms = args.dt_save_ms
    scalet = t_res_ms / 1.0  # naming convention: t{scalet}

    for scenario in args.scenario:
        tensor = simulate(
            scenario=scenario,
            grid=args.grid,
            n_frames=args.frames,
            dt_save_ms=args.dt_save_ms,
            conmul=args.conmul,
            sim_substeps=args.substeps,
            bcl_ms=args.bcl_ms,
        )

        # Filename convention: 2D_AP_{scenario}_{res}um_{timeframe}ms_{conmul}_x{scale}_t{tres}.pt
        fname = f"2D_AP_{scenario}_250um_{args.frames * int(args.dt_save_ms)}ms_{args.conmul}_x4_t{int(args.dt_save_ms)}.pt"
        save_path = out_dir / scenario
        save_path.mkdir(parents=True, exist_ok=True)
        full_path = save_path / fname
        torch.save(tensor, full_path)
        print(f"Saved {full_path}  shape={tensor.shape}  V=[{tensor[0].min():.3f},{tensor[0].max():.3f}]")


if __name__ == "__main__":
    main()
