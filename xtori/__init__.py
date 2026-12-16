"""xtori: tori of Xsuite lines, every torus on its own, as Fourier spectra.

    xtori.build_map(line, at)                               the tracker of the line, once: pass it instead of the line
    xtori.propagative(line, J=..., start=None, end=None)   circles at start after one passage to end (default: one
                                                            full turn); immediate, no Newton
    xtori.invariant(line, J=..., at=None)                  invariant tori of the one-turn map at `at` (frame Newton)
    xtori.validate(the_map, tori)                          their invariance error on 1.5 times the angles
    xtori.resonances(tori)                                 the resonance lines that drive invariant tori
    xtori.resonance_map(tori)                              the figure of the tori and of these lines
    xtori.load(path)                                       a result saved with tori.save(path)

The tori are placed by their actions J (in beam sigmas) or by physical points (x, px, y, py). CPU by default; pass an
Xsuite context (xtori.gpu_context(device)) for the GPU.
"""
import os
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')        # GPUs numbered as in nvidia-smi
from .propagative import propagative
from .invariant import invariant, validate
from .resonances import resonances
from .plots import resonance_map
from .maps import build_map, gpu_context
from .tori import PropagativeTori, InvariantTori, load
