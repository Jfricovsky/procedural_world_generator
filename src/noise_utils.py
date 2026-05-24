"""
Noise utilities for procedural world generation.
Implements Fractional Brownian Motion (FBM) using OpenSimplex.
"""

import numpy as np
from opensimplex import OpenSimplex
from typing import Optional


def generate_fbm(
    width: int,
    height: int,
    seed: int,
    scale: float = 0.05,
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    normalize: bool = True
) -> np.ndarray:
    """
    Generate a 2D Fractional Brownian Motion noise map.
    
    Args:
        width, height: Output dimensions
        seed: Random seed for reproducibility
        scale: Base frequency (smaller = larger features)
        octaves: Number of noise layers to sum
        persistence: Amplitude multiplier per octave (0.3-0.7 typical)
        lacunarity: Frequency multiplier per octave (1.5-2.5 typical)
        normalize: Scale output to [0, 1]
    
    Returns:
        2D numpy array of shape (height, width)
    """
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive")
    if octaves < 1:
        raise ValueError("Octaves must be at least 1")
    
    simplex = OpenSimplex(seed=seed)
    noise = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    frequency = scale
    max_amplitude = 0.0

    for _ in range(octaves):
        for y in range(height):
            for x in range(width):
                # Sample at current frequency
                nx = x * frequency
                ny = y * frequency
                noise[y, x] += simplex.noise2(nx, ny) * amplitude
        max_amplitude += amplitude
        amplitude *= persistence
        frequency *= lacunarity

    if normalize:
        # Map from [-max_amplitude, max_amplitude] to [0, 1]
        noise = (noise + max_amplitude) / (2 * max_amplitude)
    
    return noise


def generate_white_noise(width: int, height: int, seed: int) -> np.ndarray:
    """Simple uniform white noise for testing / comparison."""
    rng = np.random.default_rng(seed)
    return rng.random((height, width), dtype=np.float32)


def apply_domain_warp(
    base_noise: np.ndarray,
    warp_strength: float = 0.15,
    seed: int = 123
) -> np.ndarray:
    """
    Simple domain warping for more organic terrain (optional enhancement).
    Warps sampling coordinates based on a secondary noise field.
    """
    h, w = base_noise.shape
    warp_x = generate_fbm(w, h, seed, scale=0.03, octaves=2, normalize=True)
    warp_y = generate_fbm(w, h, seed + 1, scale=0.03, octaves=2, normalize=True)
    
    # Create warped coordinate grid
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    warped_x = (x_coords + (warp_x - 0.5) * warp_strength * w).clip(0, w-1)
    warped_y = (y_coords + (warp_y - 0.5) * warp_strength * h).clip(0, h-1)
    
    # Bilinear sample (simplified nearest for speed)
    warped = base_noise[warped_y.astype(int), warped_x.astype(int)]
    return warped
