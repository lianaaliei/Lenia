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
