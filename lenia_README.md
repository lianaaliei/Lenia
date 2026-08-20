# 🦠 Lenia — Continuous Artificial Life

Conway's Game of Life, but every piece of discreteness that makes it look like a grid of blinking blocks is replaced with something continuous. Cell states are real numbers between 0 and 1, not on/off. The neighborhood is a smooth radial kernel, not 8 adjacent squares. The update rule is a smooth Gaussian growth function, not a lookup table. The result looks nothing like Life — instead of blinking gliders, you get soft, amoeba-like organisms that pulse, glide, and self-organize, and it is deeply unsettling how alive they look.

**There is no creature template anywhere in this code.** The simulation starts from randomly scattered blobs of noise. Every ring, every cell-like structure you see in the output organized itself out of that noise, purely from the update rule below — discovered by the physics, not placed by hand.

## The entire rule, in full
1. **Convolve** the whole field with a smooth radial bump kernel — the continuous version of "count your neighbors." Done via FFT (multiply in frequency domain), so it's fast at any kernel radius instead of a slow pixel loop.
2. **Growth function**: pass the convolved value through a Gaussian centered on a target density. Too little neighborhood mass and a cell decays; too much and it *also* decays; only the sweet spot grows. This one nonlinearity is the entire law of the universe here.
3. **Integrate**: `state += dt * growth(convolution)`, clipped to [0,1].

That's it. Everything else — cells holding together, splitting, drifting, dying — is emergent behavior from those three steps repeated thousands of times.

## Run it

```bash
pip install numpy pillow

python lenia.py --size 256 --steps 500 --out lenia_run
```

Parameters worth playing with:
- `--mu` / `--sigma` — the center and width of the growth function. Small changes here are the difference between everything dying, everything saturating to solid white, or the rich mid-range "alive" behavior you see in the output.
- `--R` — kernel radius, controls the characteristic size of the organisms
- `--seed` — different random soup, different creatures

## Why it's cool
This is the same rule-set family (from Bertrand Chan's 2018 Lenia paper) that convinced the artificial-life research community that smoothness, not discreteness, might be the more natural substrate for emergent "life." Watching structures that look unmistakably like cells or bacteria emerge from nothing but a convolution and a bell curve is exactly the kind of thing that makes people ask if they're looking at a real biology simulation.
