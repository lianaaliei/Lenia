"""
Lenia — Continuous Artificial Life
====================================
Conway's Game of Life, but every discreteness that makes it look like a
grid of blocks is replaced with something continuous: cell states are real
numbers in [0,1], not on/off; the neighborhood is a smooth radial kernel,
not 8 adjacent squares; and the update rule is a smooth growth function,
not a lookup table. The result is qualitatively different — instead of
blinking glider patterns, you get soft, amoeba-like blobs that glide,
pulse, spin, and occasionally look disturbingly alive, all emerging
spontaneously from random noise.

There is no creature template hard-coded anywhere in this file. The
simulation starts from randomly scattered blobs of noise; every organism
you see self-organized out of that noise purely from the update rule
below, discovered independently by the physics, not placed by hand.

The math, in full:
  1. Convolve the entire field with a smooth radial "bump" kernel — this
     is the continuous analogue of "count your neighbors." Computed via
     FFT (multiplication in frequency domain) so it's fast at any kernel
     radius, not a slow pixel-by-pixel loop.
  2. Pass the convolved value through a Gaussian "growth function" centered
     on a target value — too little neighborhood mass and the cell decays,
     too much and it also decays, but in the sweet spot it grows. This
     single nonlinearity is the entire "rule" of the universe.
  3. Integrate: state += dt * growth(convolution), clipped to [0,1].

That's the whole simulation. Everything else — the blobs holding together,
gliding, spinning, dying, splitting — is emergent.

Usage:
    python lenia.py --size 256 --steps 400 --out lenia_run
"""

import argparse
import math

import numpy as np
from PIL import Image

rng = np.random.default_rng()


# ---------------------------------------------------------------------------
# Kernel & growth function (the entire "physics" of Lenia)
# ---------------------------------------------------------------------------
def bell(x, m, s):
    return np.exp(-((x - m) / s) ** 2 / 2)

def build_kernel(size, R):
    """A smooth radial bump kernel of radius R, embedded in a `size x size`
    grid and pre-shifted so FFT-based convolution is circularly correct."""
    ys, xs = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    ys = (ys - size // 2)
    xs = (xs - size // 2)
    r = np.sqrt(xs**2 + ys**2) / R
    K = bell(r, 0.5, 0.15) * (r < 1.0)
    K = K / K.sum()
    K = np.fft.ifftshift(K)  # center kernel at index [0,0] for circular conv
    return K

def growth(u, mu, sigma):
    return 2 * bell(u, mu, sigma) - 1


class Lenia:
    def __init__(self, size=256, R=13, T=10, mu=0.15, sigma=0.017, seed=None):
        self.size = size
        self.R = R
        self.dt = 1.0 / T
        self.mu = mu
        self.sigma = sigma
        if seed is not None:
            global rng
            rng = np.random.default_rng(seed)
        self.A = self._random_soup()
        self.K_fft = np.fft.fft2(build_kernel(size, R))

    def _random_soup(self):
        """Scatter random circular blobs of noise — the standard Lenia
        'soup' initialization that reliably self-organizes into gliders."""
        A = np.zeros((self.size, self.size))
        n_blobs = rng.integers(28, 40)
        ys, xs = np.meshgrid(np.arange(self.size), np.arange(self.size), indexing='ij')
        for _ in range(n_blobs):
            cy, cx = rng.uniform(0, self.size, 2)
            rad = rng.uniform(self.R*0.8, self.R*1.6)
            d2 = (ys-cy)**2 + (xs-cx)**2
            mask = d2 < rad**2
            A[mask] = np.maximum(A[mask], rng.uniform(0.4, 1.0, mask.sum()))
        return A

    def step(self):
        U = np.real(np.fft.ifft2(np.fft.fft2(self.A) * self.K_fft))
        G = growth(U, self.mu, self.sigma)
        self.A = np.clip(self.A + self.dt * G, 0, 1)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def hex_to_rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i+2],16) for i in (0,2,4)], dtype=float)

def make_gradient(colors, n=256):
    rgbs = [hex_to_rgb(c) for c in colors]
    segs = len(rgbs)-1
    out = np.zeros((n,3))
    for i in range(n):
        t = i/(n-1)*segs
        seg = min(int(t), segs-1)
        lt = t-seg
        out[i] = rgbs[seg]*(1-lt) + rgbs[seg+1]*lt
    return out.astype(np.uint8)

PALETTE = make_gradient(["#050510", "#1a1650", "#7c3aed", "#22d3ee", "#d9fbff"])

def frame_to_image(A, upscale=2):
    idx = np.clip((A*255).astype(int), 0, 255)
    rgb = PALETTE[idx]
    img = Image.fromarray(rgb.astype(np.uint8))
    if upscale != 1:
        img = img.resize((A.shape[1]*upscale, A.shape[0]*upscale), Image.BICUBIC)
    return img


def run(size, steps, out_prefix, R=13, T=10, mu=0.15, sigma=0.017, seed=None, upscale=2):
    sim = Lenia(size=size, R=R, T=T, mu=mu, sigma=sigma, seed=seed)
    frames = []
    save_every = max(1, steps//150)
    for i in range(steps):
        sim.step()
        if i % save_every == 0:
            frames.append(frame_to_image(sim.A, upscale=upscale))
        print(f"  step {i+1}/{steps}", end="\r")
    print()

    png_path = f"{out_prefix}.png"
    gif_path = f"{out_prefix}.gif"
    frames[-1].save(png_path)
    keep = frames[-100:] if len(frames) > 100 else frames
    keep[0].save(gif_path, save_all=True, append_images=keep[1:], duration=45, loop=0)
    return png_path, gif_path, sim


def main():
    parser = argparse.ArgumentParser(description="Lenia — continuous cellular automaton artificial life")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--R", type=int, default=13, help="kernel radius")
    parser.add_argument("--T", type=int, default=10, help="time resolution (1/dt)")
    parser.add_argument("--mu", type=float, default=0.15, help="growth center")
    parser.add_argument("--sigma", type=float, default=0.017, help="growth width")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default="lenia_run")
    args = parser.parse_args()

    print(f"Simulating Lenia: {args.size}x{args.size}, R={args.R}, mu={args.mu}, sigma={args.sigma}")
    png, gif, sim = run(args.size, args.steps, args.out, R=args.R, T=args.T,
                         mu=args.mu, sigma=args.sigma, seed=args.seed)
    print(f"Saved {png} and {gif}")
    print(f"Final field mean activity: {sim.A.mean():.4f}")


if __name__ == "__main__":
    main()
