import numpy as np


def analytic(x):
    """Analytic signal along the time axis, with the FFT Hilbert multiplier."""
    n = x.shape[0]
    multiplier = np.zeros(n, dtype=np.float32)
    multiplier[0] = 1
    multiplier[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        multiplier[n // 2] = 1
    return np.fft.ifft(np.fft.fft(x, axis=0) * multiplier[:, None], axis=0)


def _matrix(values):
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite, nonempty waveform matrix")
    return matrix


def fit_scales(training_waveforms):
    """Fit amplitude and envelope scales and the phase floor on training data."""
    amplitudes, envelopes = [], []
    for waveform in training_waveforms:
        matrix = _matrix(waveform)
        amplitudes.append(np.abs(matrix).ravel())
        envelopes.append(np.abs(analytic(matrix)).ravel())
    if not amplitudes:
        raise ValueError("Expected at least one training waveform")

    amplitude = float(np.quantile(np.concatenate(amplitudes), .995))
    floor, envelope = np.quantile(np.concatenate(envelopes), [.01, .995])
    if not np.isfinite([amplitude, envelope]).all() or min(amplitude, envelope) <= 0:
        raise ValueError("Training amplitude and envelope scales must be finite and positive")
    return {"amplitude": amplitude, "envelope": float(envelope), "phase_floor": float(floor)}


def build_input(waveform, representation, scales=None, *, gain_power=1.5):
    """Return a C×H×W float32 input in the original matrix geometry."""
    matrix = _matrix(waveform)
    if representation == "gray":
        values = matrix.astype(np.float64)
        lo, hi = values.min(), values.max()
        gray = np.zeros_like(matrix)
        if hi > lo:
            gray = (np.rint(255 * (values - lo) / (hi - lo)) / 255).astype(np.float32)
        return np.repeat(gray[None], 3, axis=0)

    if representation not in {"amplitude", "enhanced", "aep"}:
        raise ValueError("Unknown waveform representation")
    if scales is None:
        raise ValueError("Numeric inputs require training scales")

    amplitude_scale = float(scales["amplitude"])
    if not np.isfinite(amplitude_scale) or amplitude_scale <= 0:
        raise ValueError("Amplitude scale must be finite and positive")

    channels = np.zeros((4, *matrix.shape), dtype=np.float32)
    if representation == "enhanced":
        if not np.isfinite(gain_power) or gain_power <= 0:
            raise ValueError("Gain power must be finite and positive")
        time = np.arange(len(matrix), dtype=np.float32) / max(1, len(matrix) - 1)
        gained = matrix * (1 + 3 * time ** gain_power)[:, None]
        channels[0] = (gained - np.median(gained, axis=1, keepdims=True)) / amplitude_scale
    else:
        channels[0] = matrix / amplitude_scale

    if representation == "aep":
        envelope_scale = float(scales["envelope"])
        phase_floor = float(scales["phase_floor"])
        if (not np.isfinite([envelope_scale, phase_floor]).all()
                or envelope_scale <= 0 or phase_floor < 0):
            raise ValueError("Invalid envelope scale or phase floor")
        z = analytic(matrix)
        envelope = np.abs(z)
        phase = np.angle(z)
        valid = envelope > phase_floor
        channels[1] = envelope / envelope_scale
        channels[2] = np.where(valid, np.sin(phase), 0)
        channels[3] = np.where(valid, np.cos(phase), 0)
    return channels
