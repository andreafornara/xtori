"""xtori: tori of Xsuite lines, every torus on its own, as Fourier spectra.

    xtori.propagative(line, J=..., start=None, end=None)   circles at start after one passage to end (default: one
                                                            full turn); immediate, no Newton
    xtori.invariant(line, J=..., at=None)                  invariant tori of the one-turn map at `at` (frame Newton)
    xtori.resonances(tori)                                 the resonance lines that drive invariant tori
    xtori.load(path)                                       a result saved with tori.save(path)

The tori are placed by their actions J (in beam sigmas) or by physical points (x, px, y, py). CPU by default; pass an
Xsuite context (xtori.gpu_context(device)) for the GPU.
"""
import os
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')        # GPUs numbered as in nvidia-smi
from .propagative import propagative
from .invariant import invariant
from .resonances import resonances
from .maps import gpu_context
from .tori import PropagativeTori, InvariantTori, load
