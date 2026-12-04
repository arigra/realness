"""Physics-first range-Doppler simulators for CARRADA, RADDet, and RADIal.

This module is self-contained and intentionally separates three things that are
commonly mixed together:

1. Published sensor/grid facts.
2. Explicit scene assumptions that are configurable.
3. Optional empirical calibration hooks that may be fitted only on training data.

The renderer keeps complex phase, object geometry, and scatterer identity across
frames.  It renders fractional range/Doppler bins with the exact DFT response of
rectangular, Hann, or Hamming windows, truncated to a configurable local support.
RADIal DDMA phase coding is applied in the complex range-Doppler signal before
power is formed, so overlapping replicas interfere correctly.

The public API intentionally matches the existing project style:

    sim = CarradaSimulator(seed=7)
    out = sim.gen_sequence()
    out["x"]       # [L, range, Doppler], dB power
    out["labels"]  # one list of dictionaries per frame

Equivalent classes are RaddetSimulator and RadialSimulator.  SceneSimulator is
an alias for RadialSimulator for compatibility with the current repository.

Important scientific limitation
--------------------------------
No simulator can be certified as a perfect reproduction of a recorded dataset
from public metadata alone.  Receiver transfer functions, exact antenna arrays,
ADC scaling, weather, road material, object RCS distributions, and some signal-
processing details are not fully published.  This file therefore makes every
such choice explicit and provides calibration profiles instead of hiding fitted
values inside the physics.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

import torch


C_LIGHT = 299_792_458.0
EPS = 1.0e-12
TAU = 2.0 * math.pi
__version__ = "1.2.0"

__all__ = [
    "RadarSpec", "CalibrationProfile", "RenderConfig", "ScattererCloud",
    "EgoState", "RadarObject", "CarradaScenario", "RaddetScenario",
    "RadialScenario", "RoadType", "CoherentRDRenderer", "CarradaSimulator",
    "RaddetSimulator", "RadialSimulator", "SceneSimulator", "TrackScenario",
    "StreetScenario", "Scenario", "CARRADA_SPEC", "RADDET_SPEC",
    "RADIAL_SPEC", "RADIAL_DDMA_OFFSETS", "DDMA_OFFSETS", "CarradaSpec",
    "RaddetSpec", "RadialSpec", "object_cloud", "validate_output",
    "window", "window_dft_response", "db_to_power", "db_to_amplitude",
    "power_to_db", "self_test",
]

WindowName = Literal["none", "rect", "hann", "hamming"]
TxScheme = Literal["tdm", "ddma"]
LabelMode = Literal["centre", "power_centroid", "energy_box", "nearest_face"]
NoiseMode = Literal["adc", "rd"]


def db_to_power(x: torch.Tensor | float) -> torch.Tensor:
    value = torch.as_tensor(x, dtype=torch.float32)
    return torch.exp(value * (math.log(10.0) / 10.0))


def db_to_amplitude(x: torch.Tensor | float) -> torch.Tensor:
    value = torch.as_tensor(x, dtype=torch.float32)
    return torch.exp(value * (math.log(10.0) / 20.0))


def power_to_db(x: torch.Tensor, floor: float = EPS) -> torch.Tensor:
    return 10.0 * torch.log10(x.clamp_min(floor))


def _as_tuple(x: Sequence[float] | torch.Tensor | None) -> Optional[Tuple[float, ...]]:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return tuple(float(v) for v in x.detach().cpu().flatten())
    return tuple(float(v) for v in x)


def window(n: int, kind: WindowName = "hamming", *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return the exact symmetric window used by the simulator.

    RADIal's public processing code calls its arrays "hanning" but implements
    the symmetric Hamming formula 0.54 - 0.46 cos(2*pi*n/(N-1)).
    """
    if n < 1:
        raise ValueError("window length must be positive")
    k = torch.arange(n, dtype=torch.float32, device=device)
    if kind in ("none", "rect"):
        return torch.ones(n, dtype=torch.float32, device=device)
    if n == 1:
        return torch.ones(1, dtype=torch.float32, device=device)
    if kind == "hann":
        return 0.5 - 0.5 * torch.cos(TAU * k / (n - 1))
    if kind == "hamming":
        return 0.54 - 0.46 * torch.cos(TAU * k / (n - 1))
    raise ValueError(f"unsupported window: {kind!r}")


def _geometric_dft_sum(delta_bins: torch.Tensor, n: int) -> torch.Tensor:
    """sum_{m=0}^{n-1} exp(-j*2*pi*delta*m/n), evaluated stably.

    ``delta_bins`` is a frequency offset measured in FFT bins.  The expression
    is periodic with period ``n`` and is the continuous Dirichlet kernel with
    the phase term retained.
    """
    d = delta_bins.to(torch.float64)
    x = math.pi * d / n
    denom = torch.sin(x)
    numer = torch.sin(math.pi * d)
    ratio = torch.where(denom.abs() < 1e-12, torch.full_like(d, float(n)), numer / denom)
    phase = torch.exp(-1j * math.pi * d * (n - 1) / n)
    return (ratio.to(torch.complex128) * phase).to(torch.complex64)


def window_dft_response(delta_bins: torch.Tensor, n: int, kind: WindowName) -> torch.Tensor:
    """Normalized DFT response of a windowed fractional-bin sinusoid.

    A tone at fractional bin ``b`` contributes this complex value at integer
    output bin ``k`` when ``delta_bins = k - b``.  The response is normalized so
    an integer-bin tone has unit amplitude in its peak bin.
    """
    d = delta_bins.to(torch.float32)
    if kind in ("none", "rect"):
        h = _geometric_dft_sum(d, n)
        norm = float(n)
    elif kind in ("hann", "hamming"):
        a0, a1 = (0.5, 0.5) if kind == "hann" else (0.54, 0.46)
        # cos(2*pi*m/(N-1)) shifts a tone by N/(N-1) FFT bins.
        shift = n / (n - 1) if n > 1 else 0.0
        h = (
            a0 * _geometric_dft_sum(d, n)
            - 0.5 * a1 * _geometric_dft_sum(d - shift, n)
            - 0.5 * a1 * _geometric_dft_sum(d + shift, n)
        )
        norm = a0 * n - a1 if n > 1 else 1.0
    else:
        raise ValueError(f"unsupported window: {kind!r}")
    return h / float(norm)


@dataclass(frozen=True)
class RadarSpec:
    """Sensor and signal-processing facts for an RD map."""

    name: str
    fc_hz: float
    n_range: int
    n_doppler: int
    range_res_m: float
    velocity_res_mps: float
    frame_interval_s: float
    n_rx: int
    n_tx: int
    zero_doppler_bin: int
    tx_scheme: TxScheme
    range_window: WindowName
    doppler_window: WindowName
    max_range_m: float
    # Sign of increasing FFT bins relative to positive approaching velocity.
    # CARRADA/RADDet: +1 (approaching is above the centred zero bin).
    # RADIal: -1 (ordinary unshifted FFT convention; approaching wraps high).
    approaching_bin_sign: int = 1
    ref_rcs_dbsm: float = 10.0
    ref_range_m: float = 50.0
    ref_snr_db: float = 13.0
    radar_height_m: float = 1.0
    # Combined Tx-Rx (two-way) power-pattern half-angles: the total received
    # power is -3 dB at +/- this angle.  These are not full field-of-view values
    # and must be calibrated when the antenna pattern is not published.
    azimuth_half_power_deg: float = 60.0
    elevation_half_power_deg: float = 40.0
    # Optional physics-based receiver response.  Empirical residual correction
    # belongs in CalibrationProfile.range_gain_db, not in these fields.
    highpass_corner_m: Optional[float] = None
    highpass_order: int = 2
    lowpass_edge_fraction: Optional[float] = None
    lowpass_order: int = 6
    remove_adc_mean: bool = False
    ddma_offsets: Tuple[int, ...] = ()
    rx_positions_lambda: Optional[Tuple[float, ...]] = None
    tx_positions_lambda: Optional[Tuple[float, ...]] = None
    tx_gain_db: Optional[Tuple[float, ...]] = None
    tx_phase_rad: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("sensor name must not be empty")
        if self.fc_hz <= 0.0 or self.frame_interval_s <= 0.0:
            raise ValueError("carrier frequency and frame interval must be positive")
        if self.n_range <= 0 or self.n_doppler <= 0:
            raise ValueError("FFT sizes must be positive")
        if self.n_rx <= 0 or self.n_tx <= 0:
            raise ValueError("antenna counts must be positive")
        if self.range_res_m <= 0 or self.velocity_res_mps <= 0:
            raise ValueError("grid resolutions must be positive")
        if not 0.0 < self.max_range_m <= self.n_range * self.range_res_m + 1e-9:
            raise ValueError("max_range_m must fit inside the range grid")
        if self.ref_range_m <= 0.0:
            raise ValueError("ref_range_m must be positive")
        if self.azimuth_half_power_deg <= 0.0 or self.elevation_half_power_deg <= 0.0:
            raise ValueError("beam half-power angles must be positive")
        if not 0 <= self.zero_doppler_bin < self.n_doppler:
            raise ValueError("zero_doppler_bin is outside the Doppler grid")
        if self.approaching_bin_sign not in (-1, 1):
            raise ValueError("approaching_bin_sign must be -1 or +1")
        if self.highpass_corner_m is not None and self.highpass_corner_m <= 0.0:
            raise ValueError("highpass_corner_m must be positive or None")
        if self.highpass_order < 1 or self.lowpass_order < 1:
            raise ValueError("receiver filter orders must be positive")
        if self.lowpass_edge_fraction is not None and not 0.0 < self.lowpass_edge_fraction <= 1.0:
            raise ValueError("lowpass_edge_fraction must be in (0, 1]")
        if self.rx_positions_lambda is not None and len(self.rx_positions_lambda) != self.n_rx:
            raise ValueError("rx_positions_lambda must have one value per receiver")
        if self.tx_positions_lambda is not None and len(self.tx_positions_lambda) != self.n_tx:
            raise ValueError("tx_positions_lambda must have one value per transmitter")
        if self.tx_gain_db is not None and len(self.tx_gain_db) != self.n_tx:
            raise ValueError("tx_gain_db must have one value per transmitter")
        if self.tx_phase_rad is not None and len(self.tx_phase_rad) != self.n_tx:
            raise ValueError("tx_phase_rad must have one value per transmitter")
        if self.tx_scheme == "ddma":
            if len(self.ddma_offsets) != self.n_tx:
                raise ValueError("DDMA requires one Doppler offset per transmitter")
            if len(set(self.ddma_offsets)) != len(self.ddma_offsets):
                raise ValueError("DDMA offsets must be unique")
            if any(not 0 <= int(v) < self.n_doppler for v in self.ddma_offsets):
                raise ValueError("DDMA offsets must lie inside the Doppler grid")
        elif self.ddma_offsets:
            raise ValueError("ddma_offsets are only valid for DDMA")

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT / self.fc_hz

    # Compatibility aliases for the existing repository's sensor dataclasses.
    @property
    def wavelength(self) -> float:
        return self.wavelength_m

    @property
    def zero_doppler(self) -> int:
        return self.zero_doppler_bin

    @property
    def n_virtual(self) -> int:
        return self.n_rx * self.n_tx

    @property
    def frame_rate_hz(self) -> float:
        return 1.0 / self.frame_interval_s

    @property
    def bandwidth_hz(self) -> float:
        return C_LIGHT / (2.0 * self.range_res_m)

    @property
    def chirp_interval_s(self) -> float:
        return C_LIGHT / (2.0 * self.fc_hz * self.n_doppler * self.velocity_res_mps)

    @property
    def n_channels(self) -> int:
        return self.n_rx * self.n_tx if self.tx_scheme == "tdm" else self.n_rx

    @property
    def unambiguous_velocity_mps(self) -> float:
        return 0.5 * self.n_doppler * self.velocity_res_mps

    def doppler_bin(self, approaching_velocity_mps: torch.Tensor | float) -> torch.Tensor:
        """Map physical radial velocity to the dataset's FFT-bin convention.

        ``approaching_velocity_mps`` is positive toward the radar.  The sensor-
        specific sign is explicit because CARRADA/RADDet and RADIal use opposite
        bin directions in the project loaders.
        """
        v = torch.as_tensor(approaching_velocity_mps, dtype=torch.float32)
        out = torch.remainder(
            self.zero_doppler_bin
            + self.approaching_bin_sign * v / self.velocity_res_mps,
            self.n_doppler,
        )
        # ``torch.remainder`` is mathematically in [0, n), but float32 rounds
        # tiny negative inputs to exactly ``n`` (for example -1e-7 mod 256).
        # Keep the public coordinate contract strict even at that boundary.
        return torch.where(out >= float(self.n_doppler), out - float(self.n_doppler), out)


# Publicly documented grid facts.  Processing choices that are not published are
# deliberately visible in the dataclass and can be replaced without code edits.
CARRADA_SPEC = RadarSpec(
    name="CARRADA",
    fc_hz=77e9,
    n_range=256,
    n_doppler=64,
    range_res_m=0.1953125,
    velocity_res_mps=0.41968030701528203,
    frame_interval_s=0.10,
    n_rx=4,
    n_tx=2,
    zero_doppler_bin=32,
    tx_scheme="tdm",
    range_window="hamming",
    doppler_window="hamming",
    max_range_m=50.0,
    approaching_bin_sign=1,
    ref_range_m=50.0,
    radar_height_m=1.0,
    azimuth_half_power_deg=60.0,
    elevation_half_power_deg=40.0,
)

RADDET_SPEC = dataclasses.replace(
    CARRADA_SPEC,
    name="RADDet",
    range_res_m=0.1953125,
    velocity_res_mps=0.41968030701528203,
    frame_interval_s=0.15,
    max_range_m=50.0,
    radar_height_m=1.2,
)

RADIAL_DDMA_OFFSETS = (0, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240)
RADIAL_SPEC = RadarSpec(
    name="RADIal",
    fc_hz=77e9,
    n_range=512,
    n_doppler=256,
    range_res_m=0.20,
    velocity_res_mps=0.10,
    frame_interval_s=0.20,
    n_rx=16,
    n_tx=12,
    zero_doppler_bin=0,
    tx_scheme="ddma",
    range_window="hamming",
    doppler_window="hamming",
    max_range_m=102.2,
    approaching_bin_sign=-1,
    ref_range_m=100.0,
    radar_height_m=0.8,
    azimuth_half_power_deg=55.0,
    elevation_half_power_deg=12.0,
    highpass_corner_m=4.0,
    highpass_order=2,
    lowpass_edge_fraction=0.93,
    lowpass_order=6,
    remove_adc_mean=True,
    ddma_offsets=RADIAL_DDMA_OFFSETS,
)


@dataclass(frozen=True)
class CalibrationProfile:
    """Optional training-only empirical corrections.

    The profile is intentionally additive and explicit.  It does not alter
    geometry or labels.  A profile should be fitted on the real training split
    only and stored with provenance outside this module.
    """

    range_gain_db: Optional[Tuple[float, ...]] = None
    target_offset_db: float = 0.0
    static_offset_db: float = 0.0
    thermal_noise_offset_db: float = 0.0
    adc_noise_below_thermal_db: Optional[float] = None

    def __post_init__(self) -> None:
        if self.adc_noise_below_thermal_db is not None and self.adc_noise_below_thermal_db < 0.0:
            raise ValueError("adc_noise_below_thermal_db must be non-negative or None")

    @classmethod
    def from_range_profile(
        cls,
        real_profile_db: Sequence[float] | torch.Tensor,
        simulated_profile_db: Sequence[float] | torch.Tensor,
        **kwargs: float,
    ) -> "CalibrationProfile":
        real = torch.as_tensor(real_profile_db, dtype=torch.float32)
        sim = torch.as_tensor(simulated_profile_db, dtype=torch.float32)
        if real.shape != sim.shape or real.ndim != 1:
            raise ValueError("real and simulated range profiles must be equal-length vectors")
        gain = real - real.median() - (sim - sim.median())
        return cls(range_gain_db=_as_tuple(gain), **kwargs)


@dataclass(frozen=True)
class RenderConfig:
    # Local support for the analytic DFT kernel.  Rectangular Doppler windows
    # are always rendered over the full axis because their sinc sidelobes decay
    # too slowly to truncate safely.  Set either radius to None for a full axis.
    range_radius: Optional[int] = 8
    doppler_radius: Optional[int] = 16
    batch_size: int = 192
    thermal_noise_power_per_channel: float = 1.0
    adc_noise_below_thermal_db: float = 20.0
    noise_mode: NoiseMode = "adc"
    dc_notch_half_width: int = 0
    output_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.range_radius is not None and self.range_radius < 1:
            raise ValueError("range_radius must be positive or None")
        if self.doppler_radius is not None and self.doppler_radius < 1:
            raise ValueError("doppler_radius must be positive or None")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.thermal_noise_power_per_channel < 0:
            raise ValueError("thermal noise power must be non-negative")
        if self.noise_mode not in ("adc", "rd"):
            raise ValueError("noise_mode must be 'adc' or 'rd'")


@dataclass(eq=False)
class ScattererCloud:
    """A vectorized set of physical scatterers in world coordinates."""

    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    vx: torch.Tensor
    vy: torch.Tensor
    vz: torch.Tensor
    rcs_dbsm: torch.Tensor
    phase0: torch.Tensor
    object_id: torch.Tensor
    class_id: torch.Tensor
    is_static: torch.Tensor

    def __post_init__(self) -> None:
        fields = (
            self.x,
            self.y,
            self.z,
            self.vx,
            self.vy,
            self.vz,
            self.rcs_dbsm,
            self.phase0,
            self.object_id,
            self.class_id,
            self.is_static,
        )
        n = self.x.numel()
        if any(v.ndim != 1 or v.numel() != n for v in fields):
            raise ValueError("all ScattererCloud fields must be equal-length vectors")

    @property
    def n(self) -> int:
        return self.x.numel()

    @classmethod
    def empty(cls) -> "ScattererCloud":
        f = torch.empty(0, dtype=torch.float32)
        i = torch.empty(0, dtype=torch.long)
        b = torch.empty(0, dtype=torch.bool)
        return cls(f, f.clone(), f.clone(), f.clone(), f.clone(), f.clone(), f.clone(), f.clone(), i, i.clone(), b)

    @classmethod
    def cat(cls, clouds: Iterable["ScattererCloud"]) -> "ScattererCloud":
        cs = [c for c in clouds if c.n]
        if not cs:
            return cls.empty()
        return cls(*[torch.cat([getattr(c, name) for c in cs]) for name in cls.__dataclass_fields__])

    def to(self, device: torch.device | str) -> "ScattererCloud":
        return ScattererCloud(*[getattr(self, name).to(device) for name in self.__dataclass_fields__])


@dataclass(frozen=True)
class EgoState:
    x: float = 0.0
    y: float = 0.0
    heading_rad: float = 0.0  # 0 means +y; positive rotates toward +x
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate_radps: float = 0.0


@dataclass
class RadarObject:
    object_id: int
    class_name: str
    class_id: int
    model: Literal["vehicle", "pedestrian", "bicycle", "motorcycle"]
    x0: float
    y0: float
    heading_rad: float
    speed_mps: float
    total_rcs_dbsm: float
    length_m: float = 4.5
    width_m: float = 1.8
    height_m: float = 1.5
    gait_phase: float = 0.0
    gait_hz: float = 1.8
    wheel_radius_m: float = 0.35
    wheelbase_m: float = 1.1
    template: Dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def vx(self) -> float:
        return self.speed_mps * math.sin(self.heading_rad)

    @property
    def vy(self) -> float:
        return self.speed_mps * math.cos(self.heading_rad)

    def centre(self, t: float) -> Tuple[float, float]:
        return self.x0 + self.vx * t, self.y0 + self.vy * t


class _Random:
    def __init__(self, seed: Optional[int] = None, generator: Optional[torch.Generator] = None):
        if generator is not None and seed is not None:
            raise ValueError("pass seed or generator, not both")
        if generator is not None:
            self.g = generator
        else:
            self.g = torch.Generator()
            if seed is None:
                self.g.seed()
            else:
                self.g.manual_seed(int(seed))

    def u(self, lo: float, hi: float, shape: Sequence[int] | torch.Size = ()) -> torch.Tensor:
        return torch.rand(tuple(shape), generator=self.g) * (hi - lo) + lo

    def n(self, mean: float, std: float, shape: Sequence[int] | torch.Size = ()) -> torch.Tensor:
        return torch.randn(tuple(shape), generator=self.g) * std + mean

    def randint(self, high: int, shape: Sequence[int] | torch.Size = ()) -> torch.Tensor:
        return torch.randint(high, tuple(shape), generator=self.g)

    def poisson(self, mean: float) -> int:
        return int(torch.poisson(torch.tensor(float(mean)), generator=self.g).item())

    def choice(self, weights: Sequence[float]) -> int:
        p = torch.as_tensor(weights, dtype=torch.float32)
        if p.ndim != 1 or p.numel() == 0 or not torch.isfinite(p).all():
            raise ValueError("weights must be a finite non-empty vector")
        if bool((p < 0).any()) or float(p.sum()) <= 0.0:
            raise ValueError("weights must be non-negative with a positive sum")
        return int(torch.multinomial(p, 1, replacement=True, generator=self.g).item())


# ---------------------------------------------------------------------------
# Geometry and object scattering
# ---------------------------------------------------------------------------


def _rotate_local(x: torch.Tensor, y: torch.Tensor, heading: float) -> Tuple[torch.Tensor, torch.Tensor]:
    c, s = math.cos(heading), math.sin(heading)
    # body x is right and body y is forward
    return x * c + y * s, -x * s + y * c


def _normalize_rcs(total_dbsm: float, weights: torch.Tensor, scint_db: torch.Tensor) -> torch.Tensor:
    w = weights.clamp_min(1e-8) * db_to_power(scint_db)
    w = w / w.sum().clamp_min(EPS)
    return float(total_dbsm) + 10.0 * torch.log10(w.clamp_min(EPS))


def _make_vehicle_template(obj: RadarObject, rnd: _Random, density_per_m: float = 4.0) -> Dict[str, torch.Tensor]:
    hl, hw = obj.length_m / 2.0, obj.width_m / 2.0
    faces = (
        (-hw, -hl, hw, -hl, 0.0, -1.0),
        (-hw, hl, hw, hl, 0.0, 1.0),
        (-hw, -hl, -hw, hl, -1.0, 0.0),
        (hw, -hl, hw, hl, 1.0, 0.0),
    )
    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    zs: List[torch.Tensor] = []
    nxs: List[torch.Tensor] = []
    nys: List[torch.Tensor] = []
    base: List[torch.Tensor] = []
    surface: List[torch.Tensor] = []
    for x0, y0, x1, y1, nx, ny in faces:
        count = max(2, int(round(math.hypot(x1 - x0, y1 - y0) * density_per_m)))
        a = (torch.arange(count, dtype=torch.float32) + 0.5) / count
        xs.append(x0 + (x1 - x0) * a)
        ys.append(y0 + (y1 - y0) * a)
        zs.append(torch.full((count,), 0.65 * obj.height_m))
        nxs.append(torch.full((count,), nx))
        nys.append(torch.full((count,), ny))
        base.append(torch.ones(count))
        surface.append(torch.ones(count, dtype=torch.bool))
    # Wheels, underbody and cabin provide physically plausible persistent
    # scattering behind the nearest visible face rather than an artificial tail.
    wheel_x = torch.tensor([-0.46, 0.46, -0.46, 0.46]) * obj.width_m
    wheel_y = torch.tensor([-0.34, -0.34, 0.34, 0.34]) * obj.length_m
    body_x = torch.tensor([-0.25, 0.25, -0.25, 0.25, 0.0, 0.0]) * obj.width_m
    body_y = torch.tensor([-0.25, -0.25, 0.25, 0.25, -0.05, 0.25]) * obj.length_m
    extra_x = torch.cat([wheel_x, body_x])
    extra_y = torch.cat([wheel_y, body_y])
    extra_z = torch.cat([
        torch.full((4,), 0.30),
        torch.tensor([0.35, 0.35, 0.8, 0.8, 0.25, 0.9]) * obj.height_m,
    ])
    n_extra = extra_x.numel()
    xs.append(extra_x)
    ys.append(extra_y)
    zs.append(extra_z)
    nxs.append(torch.zeros(n_extra))
    nys.append(torch.zeros(n_extra))
    base.append(torch.full((n_extra,), 0.35))
    surface.append(torch.zeros(n_extra, dtype=torch.bool))

    x = torch.cat(xs)
    y = torch.cat(ys)
    z = torch.cat(zs)
    nx = torch.cat(nxs)
    ny = torch.cat(nys)
    base_power = torch.cat(base)
    surface_mask = torch.cat(surface)
    scint_db = rnd.n(0.0, 2.5, x.shape)

    # Define total_rcs_dbsm as the peak far-field aspect RCS, not as a value
    # renormalized independently at every view. The latter would incorrectly
    # make a vehicle equally strong from every aspect and erase self-shadowing.
    raw_power = base_power * db_to_power(scint_db)
    look = torch.arange(720, dtype=torch.float32) * (TAU / 720.0)
    dx, dy = torch.sin(look), torch.cos(look)
    incidence = (nx[:, None] * dx[None, :] + ny[:, None] * dy[None, :]).clamp_min(0.0)
    aspect_power = torch.where(
        surface_mask[:, None],
        raw_power[:, None] * incidence.square(),
        raw_power[:, None],
    ).sum(dim=0)
    reference_power = float(aspect_power.max().clamp_min(EPS))

    return {
        "x": x,
        "y": y,
        "z": z,
        "nx": nx,
        "ny": ny,
        "base": base_power,
        "surface": surface_mask,
        "scint_db": scint_db,
        "phase0": rnd.u(0.0, TAU, x.shape),
        "reference_power": torch.tensor(reference_power),
    }


def _vehicle_cloud(obj: RadarObject, t: float, radar_xy: Tuple[float, float]) -> ScattererCloud:
    if not obj.template:
        raise RuntimeError("vehicle template was not initialized")
    q = obj.template
    ox, oy = _rotate_local(q["x"], q["y"], obj.heading_rad)
    nx, ny = _rotate_local(q["nx"], q["ny"], obj.heading_rad)
    cx, cy = obj.centre(t)
    x, y, z = cx + ox, cy + oy, q["z"]
    rx, ry = radar_xy
    rr = torch.sqrt((x - rx) ** 2 + (y - ry) ** 2).clamp_min(1e-4)
    to_radar_x = (rx - x) / rr
    to_radar_y = (ry - y) / rr
    incidence = (nx * to_radar_x + ny * to_radar_y).clamp_min(0.0)
    raw_power = q["base"] * db_to_power(q["scint_db"])
    weights = torch.where(q["surface"], raw_power * incidence.square(), raw_power)
    # Near-field point geometry can make the discrete outline infinitesimally
    # exceed its far-field reference. Clamp only that numerical overshoot.
    reference = float(q["reference_power"].clamp_min(EPS))
    current = float(weights.sum())
    if current > reference:
        weights = weights * (reference / current)
    keep = weights > reference * 1e-10
    if not bool(keep.any()):
        return ScattererCloud.empty()
    rcs = float(obj.total_rcs_dbsm) + 10.0 * torch.log10(
        (weights[keep] / reference).clamp_min(EPS)
    )
    n = int(keep.sum())
    return ScattererCloud(
        x=x[keep],
        y=y[keep],
        z=z[keep],
        vx=torch.full((n,), obj.vx),
        vy=torch.full((n,), obj.vy),
        vz=torch.zeros(n),
        rcs_dbsm=rcs,
        phase0=q["phase0"][keep],
        object_id=torch.full((n,), obj.object_id, dtype=torch.long),
        class_id=torch.full((n,), obj.class_id, dtype=torch.long),
        is_static=torch.full((n,), obj.speed_mps <= 1e-6, dtype=torch.bool),
    )


def _pedestrian_cloud(obj: RadarObject, t: float) -> ScattererCloud:
    phase = TAU * obj.gait_hz * t + obj.gait_phase
    omega = TAU * obj.gait_hz
    # torso, head, two hands, two feet, two knees, pelvis
    lx = torch.tensor([0.0, 0.0, -0.28, 0.28, -0.13, 0.13, -0.11, 0.11, 0.0])
    lz = torch.tensor([1.15, 1.72, 1.05, 1.05, 0.05, 0.05, 0.55, 0.55, 0.90])
    sign = torch.tensor([0.0, 0.0, 1.0, -1.0, -1.0, 1.0, -0.55, 0.55, 0.0])
    amp = torch.tensor([0.0, 0.0, 0.35, 0.35, 0.45, 0.45, 0.22, 0.22, 0.0])
    ly = sign * amp * math.sin(phase)
    v_local_y = sign * amp * omega * math.cos(phase)
    ox, oy = _rotate_local(lx, ly, obj.heading_rad)
    _, v_swing_y = _rotate_local(torch.zeros_like(v_local_y), v_local_y, obj.heading_rad)
    v_swing_x, _ = _rotate_local(torch.zeros_like(v_local_y), v_local_y, obj.heading_rad)
    cx, cy = obj.centre(t)
    weights = torch.tensor([0.36, 0.12, 0.06, 0.06, 0.10, 0.10, 0.06, 0.06, 0.08])
    scint = obj.template["scint_db"]
    rcs = _normalize_rcs(obj.total_rcs_dbsm, weights, scint)
    n = len(weights)
    return ScattererCloud(
        x=cx + ox,
        y=cy + oy,
        z=lz,
        vx=torch.full((n,), obj.vx) + v_swing_x,
        vy=torch.full((n,), obj.vy) + v_swing_y,
        vz=torch.zeros(n),
        rcs_dbsm=rcs,
        phase0=obj.template["phase0"],
        object_id=torch.full((n,), obj.object_id, dtype=torch.long),
        class_id=torch.full((n,), obj.class_id, dtype=torch.long),
        is_static=torch.full((n,), obj.speed_mps <= 1e-6, dtype=torch.bool),
    )


def _bicycle_cloud(obj: RadarObject, t: float, motorcycle: bool = False) -> ScattererCloud:
    cx, cy = obj.centre(t)
    # Fixed frame/rider scatterers.
    fx = torch.tensor([0.0, 0.0, -0.22, 0.22, 0.0, 0.0])
    fy = torch.tensor([-0.45, 0.0, 0.2, 0.2, 0.45, 0.0]) * obj.wheelbase_m
    fz = torch.tensor([0.45, 0.75, 1.0, 1.0, 0.45, 1.35])
    fox, foy = _rotate_local(fx, fy, obj.heading_rad)
    n_rim = 12
    theta0 = obj.template["rim_theta0"]
    omega = max(obj.speed_mps, 0.05) / obj.wheel_radius_m
    theta = theta0 + omega * t
    # Pure rolling along body +y: the contact point is stationary and the top
    # of the rim travels at 2*v. Position and velocity are exact derivatives.
    rim_y_rel = obj.wheel_radius_m * torch.sin(theta)
    rim_z = obj.wheel_radius_m + obj.wheel_radius_m * torch.cos(theta)
    rim_v_forward = obj.speed_mps + obj.speed_mps * torch.cos(theta)
    rim_vz = -obj.speed_mps * torch.sin(theta)
    wheel_centres = torch.tensor([-0.5, 0.5]) * obj.wheelbase_m
    ry = torch.cat([rim_y_rel + w for w in wheel_centres])
    rx = torch.zeros(2 * n_rim)
    rz = rim_z.repeat(2)
    rvf = rim_v_forward.repeat(2)
    rvz = rim_vz.repeat(2)
    rox, roy = _rotate_local(rx, ry, obj.heading_rad)
    rvx, rvy = _rotate_local(torch.zeros_like(rvf), rvf, obj.heading_rad)

    x = torch.cat([cx + fox, cx + rox])
    y = torch.cat([cy + foy, cy + roy])
    z = torch.cat([fz, rz])
    vx = torch.cat([torch.full((len(fx),), obj.vx), rvx])
    vy = torch.cat([torch.full((len(fx),), obj.vy), rvy])
    vz = torch.cat([torch.zeros(len(fx)), rvz])
    fixed_weight = torch.tensor([0.10, 0.12, 0.08, 0.08, 0.10, 0.22])
    rim_total = 0.30 if not motorcycle else 0.20
    weights = torch.cat([fixed_weight, torch.full((2 * n_rim,), rim_total / (2 * n_rim))])
    rcs = _normalize_rcs(obj.total_rcs_dbsm, weights, obj.template["scint_db"])
    n = x.numel()
    return ScattererCloud(
        x=x,
        y=y,
        z=z,
        vx=vx,
        vy=vy,
        vz=vz,
        rcs_dbsm=rcs,
        phase0=obj.template["phase0"],
        object_id=torch.full((n,), obj.object_id, dtype=torch.long),
        class_id=torch.full((n,), obj.class_id, dtype=torch.long),
        is_static=torch.full((n,), obj.speed_mps <= 1e-6, dtype=torch.bool),
    )


def object_cloud(obj: RadarObject, t: float, radar_xy: Tuple[float, float]) -> ScattererCloud:
    if obj.model == "vehicle":
        return _vehicle_cloud(obj, t, radar_xy)
    if obj.model == "pedestrian":
        return _pedestrian_cloud(obj, t)
    if obj.model == "bicycle":
        return _bicycle_cloud(obj, t, motorcycle=False)
    if obj.model == "motorcycle":
        return _bicycle_cloud(obj, t, motorcycle=True)
    raise ValueError(f"unknown object model {obj.model!r}")


# ---------------------------------------------------------------------------
# Coherent renderer
# ---------------------------------------------------------------------------


class CoherentRDRenderer:
    def __init__(
        self,
        spec: RadarSpec,
        config: RenderConfig = RenderConfig(),
        calibration: CalibrationProfile = CalibrationProfile(),
        *,
        device: torch.device | str | None = None,
        generator: Optional[torch.Generator] = None,
    ):
        self.spec = spec
        self.cfg = config
        self.cal = calibration
        self.device = torch.device("cpu" if device is None else device)
        self.g = generator if generator is not None else torch.Generator().manual_seed(0)
        self._rx_positions = self._positions(spec.rx_positions_lambda, spec.n_rx)
        self._tx_positions = self._positions(spec.tx_positions_lambda, spec.n_tx)
        if spec.tx_scheme == "tdm":
            if spec.rx_positions_lambda is None and spec.tx_positions_lambda is None:
                # A contiguous virtual ULA is the least-committal model when the
                # exact board coordinates are not published.
                self._virtual_positions = torch.arange(spec.n_channels, dtype=torch.float32) * 0.5
            else:
                self._virtual_positions = (
                    self._tx_positions[:, None] + self._rx_positions[None, :]
                ).reshape(-1)
            tx_gain_db = (
                torch.tensor(spec.tx_gain_db, dtype=torch.float32)
                if spec.tx_gain_db is not None
                else torch.zeros(spec.n_tx, dtype=torch.float32)
            )
            tx_phase = (
                torch.tensor(spec.tx_phase_rad, dtype=torch.float32)
                if spec.tx_phase_rad is not None
                else torch.zeros(spec.n_tx, dtype=torch.float32)
            )
            self._virtual_gain = db_to_amplitude(tx_gain_db).repeat_interleave(spec.n_rx)
            self._virtual_phase = tx_phase.repeat_interleave(spec.n_rx)
        else:
            self._virtual_positions = torch.empty(0)
            self._virtual_gain = torch.empty(0)
            self._virtual_phase = torch.empty(0)
        self._range_gain = self._make_range_gain()
        self._receiver_gain = self._make_receiver_gain()
        self._window_r_cpu = window(spec.n_range, spec.range_window, device="cpu")
        self._window_d_cpu = window(spec.n_doppler, spec.doppler_window, device="cpu")
        self._mean_dc_linear, self._mean_dc_kernel = self._make_mean_dc_kernel()

    @staticmethod
    def _positions(values: Optional[Tuple[float, ...]], n: int) -> torch.Tensor:
        if values is None:
            return torch.arange(n, dtype=torch.float32) * 0.5
        if len(values) != n:
            raise ValueError("antenna position vector has wrong length")
        return torch.tensor(values, dtype=torch.float32)

    @staticmethod
    def _circular_support(n: int, centre: int, radius: Optional[int], device: torch.device) -> torch.Tensor:
        """Unique FFT-bin support around ``centre`` on a circular axis."""
        if radius is None or 2 * radius + 1 >= n:
            return torch.arange(n, dtype=torch.long, device=device)
        return torch.remainder(
            centre + torch.arange(-radius, radius + 1, dtype=torch.long, device=device),
            n,
        )

    def _make_mean_dc_kernel(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Windowed FFT response of the constant removed by ADC mean subtraction.

        Mean subtraction is global in the ADC domain.  A fractional target tone
        therefore creates a small *separate* window response at zero range and
        zero Doppler.  It must not be subtracted around the target peak.  The
        kernel is shared by all returns, so only one complex scalar per channel
        and batch is accumulated at run time.
        """
        spec, cfg = self.spec, self.cfg
        if not spec.remove_adc_mean:
            return (
                torch.empty(0, dtype=torch.long, device=self.device),
                torch.empty(0, dtype=torch.complex64, device=self.device),
            )
        ridx = self._circular_support(spec.n_range, 0, cfg.range_radius, self.device)
        didx = self._circular_support(
            spec.n_doppler,
            spec.zero_doppler_bin,
            cfg.doppler_radius,
            self.device,
        )
        kr = window_dft_response(ridx.float(), spec.n_range, spec.range_window).to(self.device)
        # Output Doppler coordinates may be shifted (CARRADA/RADDet).  The ADC
        # constant itself is always raw frequency zero, which appears at the
        # dataset's declared zero-Doppler output bin.
        kd = window_dft_response(
            didx.float() - float(spec.zero_doppler_bin),
            spec.n_doppler,
            spec.doppler_window,
        ).to(self.device)
        linear = ridx[:, None] * spec.n_doppler + didx[None, :]
        return linear.reshape(-1), (kr[:, None] * kd[None, :]).reshape(-1)

    def _make_range_gain(self) -> torch.Tensor:
        if self.cal.range_gain_db is None:
            return torch.ones(self.spec.n_range, dtype=torch.float32, device=self.device)
        if len(self.cal.range_gain_db) != self.spec.n_range:
            raise ValueError("calibration range_gain_db length does not match n_range")
        return db_to_power(torch.tensor(self.cal.range_gain_db, dtype=torch.float32, device=self.device))

    def _make_receiver_gain(self) -> torch.Tensor:
        """Physics-prior IF/anti-alias response as a power gain by range row."""
        spec = self.spec
        r = torch.arange(spec.n_range, dtype=torch.float32, device=self.device) * spec.range_res_m
        gain = torch.ones_like(r)
        if spec.highpass_corner_m is not None:
            # Butterworth high-pass power response.  Range is proportional to
            # FMCW beat frequency, so the same formula applies on this axis.
            x = (r / max(spec.highpass_corner_m, 1e-6)).clamp_min(0.0)
            gain = gain * (x.pow(2 * spec.highpass_order) /
                           (1.0 + x.pow(2 * spec.highpass_order)))
        if spec.lowpass_edge_fraction is not None:
            edge = max(spec.lowpass_edge_fraction * spec.max_range_m, spec.range_res_m)
            gain = gain / (1.0 + (r / edge).pow(2 * spec.lowpass_order))
        return gain.clamp_min(1e-12)

    @staticmethod
    def _sample_power_gain(gain: torch.Tensor, fractional_bin: torch.Tensor) -> torch.Tensor:
        """Linearly sample a non-negative power-gain curve at fractional bins."""
        if gain.ndim != 1 or gain.numel() < 1:
            raise ValueError("gain must be a non-empty vector")
        x = fractional_bin.clamp(0.0, float(gain.numel() - 1))
        lo = torch.floor(x).long()
        hi = torch.clamp(lo + 1, max=gain.numel() - 1)
        frac = x - lo.float()
        return gain[lo] * (1.0 - frac) + gain[hi] * frac

    def output_snr_db(
        self,
        pre_receiver_snr_db: torch.Tensor,
        fractional_range_bin: torch.Tensor,
    ) -> torch.Tensor:
        """Approximate SNR after receiver filtering and the ADC noise floor.

        The analogue receiver and optional digital range calibration scale the
        target and front-end thermal noise together.  ADC noise is added after
        those gains, so strongly attenuated near-range tones can become
        undetectable even when their pre-receiver SNR is high.
        """
        device = pre_receiver_snr_db.device
        rb = fractional_range_bin.to(device)
        receiver_gain = self._sample_power_gain(
            self._receiver_gain.to(device), rb
        )
        range_gain = self._sample_power_gain(
            self._range_gain.to(device), rb
        )
        total_gain = (receiver_gain * range_gain).clamp_min(EPS)
        thermal_power = (
            self.cfg.thermal_noise_power_per_channel
            * float(db_to_power(self.cal.thermal_noise_offset_db))
        )
        if thermal_power <= 0.0:
            return torch.full_like(pre_receiver_snr_db, float("inf"))
        adc_below = (
            self.cal.adc_noise_below_thermal_db
            if self.cal.adc_noise_below_thermal_db is not None
            else self.cfg.adc_noise_below_thermal_db
        )
        adc_power = thermal_power * 10.0 ** (-adc_below / 10.0)
        signal_power = db_to_power(pre_receiver_snr_db).to(device) * total_gain
        noise_power = thermal_power * total_gain + adc_power
        return power_to_db(signal_power / noise_power.clamp_min(EPS))

    def _complex_noise_rd(self, shape: Sequence[int], power: float) -> torch.Tensor:
        """Independent complex Gaussian noise directly in RD cells."""
        if power <= 0.0:
            return torch.zeros(tuple(shape), dtype=torch.complex64, device=self.device)
        z = torch.randn((*shape, 2), generator=self.g, dtype=torch.float32)
        z = torch.view_as_complex(z.contiguous()) * math.sqrt(power / 2.0)
        return z.to(self.device)

    def _complex_noise_from_adc(
        self,
        channels: int,
        power_per_rd_cell: float,
        pre_adc_range_power_gain: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Windowed ADC-white noise transformed to RD.

        This reproduces the adjacent-cell correlation induced by the dataset's
        FFT windows.  The variance is normalized so every RD cell has the
        requested expected complex power before receiver-range gain.
        """
        nr, nd = self.spec.n_range, self.spec.n_doppler
        if power_per_rd_cell <= 0.0:
            return torch.zeros((channels, nr, nd), dtype=torch.complex64, device=self.device)
        wr, wd = self._window_r_cpu, self._window_d_cpu
        norm = float(wr.sum() * wd.sum())
        energy = float(wr.square().sum() * wd.square().sum())
        adc_variance = power_per_rd_cell * norm * norm / max(energy, EPS)
        z = torch.randn((channels, nr, nd, 2), generator=self.g, dtype=torch.float32)
        adc = torch.view_as_complex(z.contiguous()) * math.sqrt(adc_variance / 2.0)
        if pre_adc_range_power_gain is not None:
            if tuple(pre_adc_range_power_gain.shape) != (nr,):
                raise ValueError("pre_adc_range_power_gain has the wrong shape")
            # The analogue IF response acts before ADC offset removal.  Apply
            # its magnitude response in fast-time frequency, return to the ADC
            # domain, and only then remove the sample mean as rpl.py does.
            fast_spectrum = torch.fft.fft(adc, dim=-2)
            fast_spectrum = fast_spectrum * torch.sqrt(
                pre_adc_range_power_gain.to(fast_spectrum.device)
            )[None, :, None]
            adc = torch.fft.ifft(fast_spectrum, dim=-2)
        if self.spec.remove_adc_mean:
            adc = adc - adc.mean(dim=(-2, -1), keepdim=True)
        adc = adc * wr[None, :, None] * wd[None, None, :]
        rd = torch.fft.fft2(adc, dim=(-2, -1)) / norm
        return rd.to(self.device)

    def _complex_noise(
        self,
        shape: Sequence[int],
        power: float,
        pre_adc_range_power_gain: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.cfg.noise_mode == "rd":
            out = self._complex_noise_rd(shape, power)
            if pre_adc_range_power_gain is not None:
                out = out * torch.sqrt(pre_adc_range_power_gain)[None, :, None]
            return out
        if len(shape) != 3:
            raise ValueError("ADC-domain noise requires [channels, range, Doppler] shape")
        return self._complex_noise_from_adc(
            int(shape[0]), power, pre_adc_range_power_gain
        )

    def _summed_channel_power_jitter(self, shape: Sequence[int]) -> torch.Tensor:
        """Power variation for the sum of independent complex-noise channels.

        The power in one complex Gaussian channel is exponential.  Summing
        ``C`` independent channels gives a Gamma distribution with shape ``C``.
        The returned samples are divided by the Gamma median (using the accurate
        Wilson-Hilferty approximation) because the DC-notch baseline is a row
        median, not a row mean.
        """
        channels = self.spec.n_channels
        if channels < 1:
            raise ValueError("at least one receiver channel is required")
        z = torch.randn(
            (channels, *tuple(shape), 2),
            generator=self.g,
            dtype=torch.float32,
        )
        complex_noise = torch.view_as_complex(z.contiguous()) / math.sqrt(2.0)
        unit_mean_power = complex_noise.abs().square().sum(dim=0) / float(channels)
        median_to_mean = (1.0 - 1.0 / (9.0 * channels)) ** 3
        return (unit_mean_power / median_to_mean).to(self.device)

    def _beam_gain_db(self, az: torch.Tensor, el: torch.Tensor) -> torch.Tensor:
        # Gaussian *two-way received-power* beam: -3 dB at the specified
        # half-angle.  The convention is explicit to avoid confusing a full
        # field of view or one-way antenna HPBW with this model parameter.
        az_hp = math.radians(self.spec.azimuth_half_power_deg)
        el_hp = math.radians(self.spec.elevation_half_power_deg)
        return -3.0 * (az / max(az_hp, 1e-6)).pow(2) - 3.0 * (el / max(el_hp, 1e-6)).pow(2)

    def _transform(
        self, cloud: ScattererCloud, ego: EgoState
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xw, yw, zw = cloud.x, cloud.y, cloud.z
        dx, dy = xw - ego.x, yw - ego.y
        c, s = math.cos(ego.heading_rad), math.sin(ego.heading_rad)
        xr = dx * c - dy * s
        yr = dx * s + dy * c
        zr = zw - self.spec.radar_height_m
        dvx, dvy = cloud.vx - ego.vx, cloud.vy - ego.vy
        vxr = dvx * c - dvy * s - ego.yaw_rate_radps * yr
        vyr = dvx * s + dvy * c + ego.yaw_rate_radps * xr
        vzr = cloud.vz
        rng = torch.sqrt(xr.square() + yr.square() + zr.square()).clamp_min(1e-4)
        az = torch.atan2(xr, yr)
        horizontal = torch.sqrt(xr.square() + yr.square()).clamp_min(1e-4)
        el = torch.atan2(zr, horizontal)
        v_app = -(xr * vxr + yr * vyr + zr * vzr) / rng
        return rng, az, el, v_app, xr, yr

    def _effective_returns(
        self,
        cloud: ScattererCloud,
        ego: EgoState,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        spec = self.spec
        rng, az, el, v_app, _, _ = self._transform(cloud, ego)
        keep = (
            (rng >= spec.range_res_m * 0.5)
            & (rng < spec.max_range_m)
            & (az.abs() < math.pi / 2)
        )
        if not bool(keep.any()):
            empty = torch.empty(0, dtype=torch.float32, device=self.device)
            return empty, empty, empty, empty, empty
        rng = rng[keep].to(self.device)
        az = az[keep].to(self.device)
        el = el[keep].to(self.device)
        v_app = v_app[keep].to(self.device)
        rcs = cloud.rcs_dbsm[keep].to(self.device)
        phase0 = cloud.phase0[keep].to(self.device)
        static = cloud.is_static[keep].to(self.device)
        snr_db = (
            spec.ref_snr_db
            + (rcs - spec.ref_rcs_dbsm)
            - 40.0 * torch.log10(rng / spec.ref_range_m)
            + self._beam_gain_db(az, el)
            + torch.where(static, torch.tensor(self.cal.static_offset_db, device=self.device), torch.tensor(self.cal.target_offset_db, device=self.device))
        )
        rb = rng / spec.range_res_m
        receiver_power_gain = self._sample_power_gain(self._receiver_gain, rb)
        amp = (
            db_to_amplitude(snr_db).to(self.device)
            * torch.sqrt(receiver_power_gain)
        )
        phase = phase0 - 4.0 * math.pi * rng / spec.wavelength_m
        db = spec.doppler_bin(v_app)
        return rb, db, az, amp, phase

    def _add_batch(
        self,
        grids: torch.Tensor,
        rb: torch.Tensor,
        db: torch.Tensor,
        az: torch.Tensor,
        amp: torch.Tensor,
        phase: torch.Tensor,
        channel_positions_lambda: torch.Tensor,
        channel_gain: Optional[torch.Tensor] = None,
        channel_phase: Optional[torch.Tensor] = None,
    ) -> None:
        """Coherently add a batch of fractional-bin point returns.

        Range support may be truncated because out-of-band range bins do not
        wrap. Doppler is circular. A rectangular Doppler window has long sinc
        sidelobes, so it is evaluated over the full axis to avoid duplicate
        wrapped indices and silently missing energy.
        """
        spec, cfg = self.spec, self.cfg
        b = rb.numel()
        if b == 0:
            return

        if cfg.range_radius is None:
            ridx = torch.arange(spec.n_range, device=self.device)[None, :].expand(b, -1)
        else:
            roff = torch.arange(-cfg.range_radius, cfg.range_radius + 1, device=self.device)
            r0 = torch.floor(rb).long()
            ridx = r0[:, None] + roff[None, :]

        full_doppler = cfg.doppler_radius is None or spec.doppler_window in ("none", "rect")
        if full_doppler:
            didx = torch.arange(spec.n_doppler, device=self.device)[None, :].expand(b, -1)
        else:
            doff = torch.arange(-cfg.doppler_radius, cfg.doppler_radius + 1, device=self.device)
            d0 = torch.floor(db).long()
            didx = torch.remainder(d0[:, None] + doff[None, :], spec.n_doppler)

        rkeep = (ridx >= 0) & (ridx < spec.n_range)
        kr = window_dft_response(
            ridx.float() - rb[:, None], spec.n_range, spec.range_window
        ).to(self.device)
        kd = window_dft_response(
            didx.float() - db[:, None], spec.n_doppler, spec.doppler_window
        ).to(self.device)
        kr = kr * rkeep
        kernel = kr[:, :, None] * kd[:, None, :]
        mean_coeff: Optional[torch.Tensor] = None
        if spec.remove_adc_mean:
            # rpl.py subtracts each Rx channel's unwindowed frame mean before
            # both FFTs.  The mean uses the *raw* Doppler tone before any output
            # shift, while its FFT response is centred at the declared output
            # zero-Doppler bin.  The separate DC response is added below.
            raw_db = torch.remainder(db - float(spec.zero_doppler_bin), spec.n_doppler)
            mu_r = _geometric_dft_sum(-rb, spec.n_range) / float(spec.n_range)
            mu_d = _geometric_dft_sum(-raw_db, spec.n_doppler) / float(spec.n_doppler)
            mean_coeff = mu_r * mu_d
        linear = (
            ridx.clamp(0, spec.n_range - 1)[:, :, None] * spec.n_doppler
            + didx[:, None, :]
        )
        linear_flat = linear.reshape(-1)
        kernel_flat = kernel.reshape(b, -1)
        base = amp.to(torch.complex64) * torch.exp(1j * phase.to(torch.complex64))
        sin_az = torch.sin(az)
        flat = grids.view(grids.shape[0], -1)
        positions = channel_positions_lambda.to(self.device)
        if positions.numel() != grids.shape[0]:
            raise ValueError("channel position count does not match renderer channels")
        gains = (
            torch.ones(grids.shape[0], dtype=torch.float32, device=self.device)
            if channel_gain is None
            else channel_gain.to(self.device)
        )
        phases = (
            torch.zeros(grids.shape[0], dtype=torch.float32, device=self.device)
            if channel_phase is None
            else channel_phase.to(self.device)
        )
        if gains.numel() != grids.shape[0] or phases.numel() != grids.shape[0]:
            raise ValueError("channel gain/phase count does not match renderer channels")
        for ch in range(grids.shape[0]):
            spatial_phase = TAU * positions[ch] * sin_az + phases[ch]
            spatial = gains[ch] * torch.exp(1j * spatial_phase.to(torch.complex64))
            channel_base = base * spatial
            contrib = channel_base[:, None] * kernel_flat
            flat[ch].index_add_(0, linear_flat, contrib.reshape(-1))
            if mean_coeff is not None and self._mean_dc_linear.numel():
                # ADC mean subtraction removes one constant equal to the sum of
                # all tone means in this channel.  Because the DC kernel is
                # common, aggregate first instead of rendering it per target.
                scalar = -(channel_base * mean_coeff).sum()
                flat[ch].index_add_(
                    0,
                    self._mean_dc_linear,
                    scalar * self._mean_dc_kernel,
                )

    def render(self, cloud: ScattererCloud, ego: EgoState = EgoState()) -> torch.Tensor:
        spec, cfg = self.spec, self.cfg
        rb, db, az, amp, phase = self._effective_returns(cloud, ego)
        grids = torch.zeros((spec.n_channels, spec.n_range, spec.n_doppler), dtype=torch.complex64, device=self.device)
        if rb.numel():
            if spec.tx_scheme == "tdm":
                positions = self._virtual_positions
                for a in range(0, rb.numel(), cfg.batch_size):
                    sl = slice(a, min(a + cfg.batch_size, rb.numel()))
                    self._add_batch(
                        grids,
                        rb[sl],
                        db[sl],
                        az[sl],
                        amp[sl],
                        phase[sl],
                        positions,
                        self._virtual_gain,
                        self._virtual_phase,
                    )
            else:
                # Expand each physical return into the DDMA-coded tones before
                # complex summation and square-law detection. This preserves
                # interference between overlapping targets and replicas.
                offsets = torch.tensor(spec.ddma_offsets, dtype=torch.float32, device=self.device)
                tx_pos = self._tx_positions.to(self.device)
                rx_pos = self._rx_positions.to(self.device)
                tx_gain_db = (
                    torch.tensor(spec.tx_gain_db, dtype=torch.float32, device=self.device)
                    if spec.tx_gain_db is not None
                    else torch.zeros(spec.n_tx, dtype=torch.float32, device=self.device)
                )
                tx_phase0 = (
                    torch.tensor(spec.tx_phase_rad, dtype=torch.float32, device=self.device)
                    if spec.tx_phase_rad is not None
                    else torch.zeros(spec.n_tx, dtype=torch.float32, device=self.device)
                )
                tx_gain = db_to_amplitude(tx_gain_db).to(self.device)
                m = rb.numel()
                rb_e = rb[:, None].expand(m, spec.n_tx).reshape(-1)
                db_e = torch.remainder(db[:, None] + offsets[None, :], spec.n_doppler).reshape(-1)
                az_e = az[:, None].expand(m, spec.n_tx).reshape(-1)
                amp_e = (amp[:, None] * tx_gain[None, :]).reshape(-1)
                tx_phase = TAU * tx_pos[None, :] * torch.sin(az)[:, None]
                phase_e = (phase[:, None] + tx_phase + tx_phase0[None, :]).reshape(-1)
                for a in range(0, rb_e.numel(), cfg.batch_size):
                    sl = slice(a, min(a + cfg.batch_size, rb_e.numel()))
                    self._add_batch(
                        grids,
                        rb_e[sl],
                        db_e[sl],
                        az_e[sl],
                        amp_e[sl],
                        phase_e[sl],
                        rx_pos,
                    )

        thermal_power = (
            cfg.thermal_noise_power_per_channel
            * float(db_to_power(self.cal.thermal_noise_offset_db))
        )
        # Receiver-front-end thermal noise passes through the analogue IF
        # response before ADC mean removal.  Signal tones were already scaled
        # by the response at their own beat frequency in ``_effective_returns``;
        # applying it again by output row would incorrectly suppress the DC
        # correction produced by mean subtraction.
        grids = grids + self._complex_noise(
            grids.shape,
            thermal_power,
            pre_adc_range_power_gain=self._receiver_gain,
        )
        # Optional empirical range calibration is a separate, explicitly
        # digital correction and is therefore applied after the physical chain.
        grids = grids * torch.sqrt(self._range_gain)[None, :, None]
        adc_below = (
            self.cal.adc_noise_below_thermal_db
            if self.cal.adc_noise_below_thermal_db is not None
            else cfg.adc_noise_below_thermal_db
        )
        adc_power = thermal_power * 10.0 ** (-adc_below / 10.0)
        grids = grids + self._complex_noise(grids.shape, adc_power)
        power = grids.abs().square().sum(dim=0)
        if cfg.dc_notch_half_width > 0:
            z = spec.zero_doppler_bin
            notch = torch.tensor(
                [
                    (z + k) % spec.n_doppler
                    for k in range(-cfg.dc_notch_half_width, cfg.dc_notch_half_width + 1)
                ],
                dtype=torch.long,
                device=power.device,
            ).unique()
            clean = torch.ones(spec.n_doppler, dtype=torch.bool, device=power.device)
            clean[notch] = False
            if not bool(clean.any()):
                raise ValueError("DC notch cannot cover the full Doppler axis")
            # Estimate once from untouched cells, then add independent power
            # variation.  Repeating a row median exactly would create a smooth,
            # detector-learnable stripe and updating it column-by-column would
            # make the result depend on fill order.
            baseline = power[:, clean].median(dim=1).values.clamp_min(EPS)
            jitter = self._summed_channel_power_jitter(
                (spec.n_range, notch.numel())
            ).to(power.device)
            power[:, notch] = baseline[:, None] * jitter
        return power_to_db(power).to(cfg.output_dtype).cpu()


# ---------------------------------------------------------------------------
# Dataset-specific scene samplers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CarradaScenario:
    p_empty: float = 1.0 - 7193.0 / 12666.0
    two_object_probability: float = 0.42
    class_weights: Tuple[float, float, float] = (2908.0, 1595.0, 3375.0)
    pedestrian_speed_mps: Tuple[float, float] = (0.5, 2.0)
    cyclist_speed_mps: Tuple[float, float] = (2.5, 8.0)
    car_speed_mps: Tuple[float, float] = (2.0, 11.0)
    initial_range_m: Tuple[float, float] = (3.0, 45.0)
    azimuth_deg: Tuple[float, float] = (-60.0, 60.0)
    ground_scatterers: int = 900
    ground_sigma0_db: float = -25.0
    ground_scint_db: float = 6.0
    poles_mean: float = 2.0
    pole_rcs_dbsm: Tuple[float, float] = (5.0, 4.0)
    label_mode: LabelMode = "power_centroid"
    label_snr_threshold_db: float = 0.0


@dataclass(frozen=True)
class RaddetScenario:
    objects_mean: float = 28536.0 / 10158.0
    class_names: Tuple[str, ...] = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
    class_weights: Tuple[float, ...] = (6506.0, 934.0, 17004.0, 88.0, 217.0, 3787.0)
    initial_range_m: Tuple[float, float] = (3.0, 46.0)
    azimuth_deg: Tuple[float, float] = (-60.0, 60.0)
    ground_scatterers: int = 1100
    ground_sigma0_db: float = -25.0
    ground_scint_db: float = 6.0
    facade_offset_m: Tuple[float, float] = (6.0, 15.0)
    facade_rcs_per_m_dbsm: float = -5.0
    poles_mean: float = 6.0
    parked_mean: float = 3.0
    label_mode: LabelMode = "centre"
    label_snr_threshold_db: float = 0.0


@dataclass(frozen=True)
class RoadType:
    name: str
    ego_speed_mps: Tuple[float, float]
    p_stopped: float
    half_width_m: Tuple[float, float]
    vehicle_speed_mps: Tuple[float, float]
    p_oncoming: float
    curb_coverage: float
    guardrail_coverage: float
    facade_coverage: float
    parked_coverage: float
    trees_per_100m: float
    poles_per_100m: float


ROAD_TYPES: Mapping[str, RoadType] = {
    "city": RoadType("city", (0.0, 14.0), 0.20, (3.5, 7.0), (0.0, 14.0), 0.40, 0.70, 0.0, 0.60, 0.50, 4.0, 5.0),
    "highway": RoadType("highway", (22.0, 36.0), 0.0, (5.5, 9.0), (20.0, 36.0), 0.15, 0.0, 0.90, 0.0, 0.0, 1.0, 2.0),
    "countryside": RoadType("countryside", (12.0, 25.0), 0.0, (3.0, 5.0), (10.0, 25.0), 0.50, 0.20, 0.30, 0.05, 0.0, 15.0, 3.0),
}


@dataclass(frozen=True)
class RadialScenario:
    road_types: Tuple[str, ...] = ("city", "highway", "countryside")
    vehicles_per_frame: float = 9550.0 / 8252.0
    ground_scatterers: int = 1400
    ground_sigma0_db: float = -25.0
    ground_scint_db: float = 6.0
    structure_scatterers_per_m: float = 2.0
    segment_length_m: Tuple[float, float] = (8.0, 40.0)
    gap_length_m: Tuple[float, float] = (3.0, 15.0)
    traffic_speed_std_base_mps: float = 1.0
    traffic_speed_std_fraction: float = 0.15
    # Simple ego-footprint model used only to reject actual traffic collisions.
    # Passing vehicles in another lane are allowed to come close to the radar;
    # the static-radar circular-clearance rule is intentionally not used here.
    ego_width_m: float = 1.8
    traffic_lateral_gap_m: float = 0.5
    traffic_front_gap_m: float = 2.0
    label_mode: LabelMode = "nearest_face"
    # The public task is vehicle detection, not moving-object detection.  A
    # traffic vehicle remains labelled when its sampled world speed is zero.
    label_stationary_traffic: bool = True
    # Whether roadside parked cars are annotated is dataset-dependent and must
    # be checked empirically.  Keep that separate from stationary traffic.
    label_parked_vehicles: bool = False


class BaseSimulator:
    def __init__(
        self,
        spec: RadarSpec,
        *,
        seq_len: int = 8,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        device: torch.device | str | None = None,
        render_config: RenderConfig = RenderConfig(),
        calibration: CalibrationProfile = CalibrationProfile(),
        object_clearance_m: float = 2.0,
        max_object_sampling_attempts: int = 128,
    ):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        if object_clearance_m < 0.0:
            raise ValueError("object_clearance_m must be non-negative")
        if max_object_sampling_attempts < 1:
            raise ValueError("max_object_sampling_attempts must be positive")
        self.spec = spec
        self.L = int(seq_len)
        self.object_clearance_m = float(object_clearance_m)
        self.max_object_sampling_attempts = int(max_object_sampling_attempts)
        self.rnd = _Random(seed, generator)
        self.device = torch.device("cpu" if device is None else device)
        self.renderer = CoherentRDRenderer(
            spec,
            render_config,
            calibration,
            device=self.device,
            generator=self.rnd.g,
        )
        self.calibration = calibration
        self._trajectory_rejections = 0

    def _sample_motion(self, r0: float, az0: float, speed: float) -> float:
        los = az0
        kind = int(self.rnd.randint(3).item())  # approach, recede, crossing
        if kind == 0:
            heading = los + math.pi
        elif kind == 1:
            heading = los
        else:
            heading = los + (math.pi / 2.0 if float(self.rnd.u(0, 1)) < 0.5 else -math.pi / 2.0)
        return heading + math.radians(float(self.rnd.n(0.0, 7.0)))

    def _minimum_relative_centre_range(
        self,
        obj: RadarObject,
        *,
        ego_vx: float = 0.0,
        ego_vy: float = 0.0,
    ) -> float:
        """Minimum continuous centre range over the generated sequence.

        A continuous check is deliberately stricter than checking only frame
        timestamps: a fast object must not pass through the radar between two
        frames and reappear on the other side.
        """
        duration = max(0.0, (self.L - 1) * self.spec.frame_interval_s)
        rvx = obj.vx - ego_vx
        rvy = obj.vy - ego_vy
        speed2 = rvx * rvx + rvy * rvy
        if speed2 <= EPS or duration <= 0.0:
            t_closest = 0.0
        else:
            t_closest = -(obj.x0 * rvx + obj.y0 * rvy) / speed2
            t_closest = min(max(t_closest, 0.0), duration)
        x = obj.x0 + rvx * t_closest
        y = obj.y0 + rvy * t_closest
        return math.hypot(x, y)

    def _trajectory_is_safe(
        self,
        obj: RadarObject,
        *,
        ego_vx: float = 0.0,
        ego_vy: float = 0.0,
    ) -> bool:
        # A bounding circle covers every body scatterer for all headings.  The
        # additional clearance prevents near-field singularities and physically
        # impossible trajectories through the sensor housing.
        body_radius = 0.5 * math.hypot(obj.length_m, obj.width_m)
        required = self.object_clearance_m + body_radius
        return self._minimum_relative_centre_range(
            obj, ego_vx=ego_vx, ego_vy=ego_vy
        ) >= required

    def _make_object(
        self,
        oid: int,
        class_name: str,
        class_id: int,
        model: str,
        speed_range: Tuple[float, float],
        range_range: Tuple[float, float],
        azimuth_deg: Tuple[float, float],
        total_rcs_dbsm: Tuple[float, float] | float,
        size: Tuple[float, float, float] = (4.5, 1.8, 1.5),
    ) -> RadarObject:
        obj: Optional[RadarObject] = None
        for _ in range(self.max_object_sampling_attempts):
            speed = float(self.rnd.u(*speed_range))
            r0 = float(self.rnd.u(*range_range))
            az = math.radians(float(self.rnd.u(*azimuth_deg)))
            x0, y0 = r0 * math.sin(az), r0 * math.cos(az)
            heading = self._sample_motion(r0, az, speed)
            if isinstance(total_rcs_dbsm, tuple):
                rcs = float(self.rnd.n(*total_rcs_dbsm))
            else:
                rcs = float(total_rcs_dbsm)
            candidate = RadarObject(
                object_id=oid,
                class_name=class_name,
                class_id=class_id,
                model=model,  # type: ignore[arg-type]
                x0=x0,
                y0=y0,
                heading_rad=heading,
                speed_mps=speed,
                total_rcs_dbsm=rcs,
                length_m=size[0],
                width_m=size[1],
                height_m=size[2],
                gait_phase=float(self.rnd.u(0.0, TAU)),
            )
            if self._trajectory_is_safe(candidate):
                obj = candidate
                break
            self._trajectory_rejections += 1
        if obj is None:
            raise RuntimeError(
                f"could not sample a safe {class_name!r} trajectory after "
                f"{self.max_object_sampling_attempts} attempts"
            )
        if model == "vehicle":
            obj.template = _make_vehicle_template(obj, self.rnd)
        elif model == "pedestrian":
            n = 9
            obj.template = {"phase0": self.rnd.u(0.0, TAU, (n,)), "scint_db": self.rnd.n(0.0, 2.5, (n,))}
        else:
            n = 6 + 24
            obj.template = {
                "phase0": self.rnd.u(0.0, TAU, (n,)),
                "scint_db": self.rnd.n(0.0, 2.5, (n,)),
                "rim_theta0": (
                    torch.arange(12, dtype=torch.float32) * (TAU / 12.0)
                    + float(self.rnd.u(0.0, TAU))
                ),
            }
        return obj

    def _static_ground(
        self,
        count: int,
        xmax: float,
        ymax: float,
        sigma0_db: float,
        scint_std_db: float = 6.0,
    ) -> ScattererCloud:
        x = self.rnd.u(-xmax, xmax, (count,))
        y = self.rnd.u(0.5, ymax, (count,))
        area = (2.0 * xmax * (ymax - 0.5)) / max(count, 1)
        # sigma0 is normalized RCS per square metre.  Multiplying by the
        # represented patch area makes the total clutter power approximately
        # invariant to the chosen number of Monte-Carlo scatterers.
        rcs = (
            sigma0_db
            + 10.0 * math.log10(max(area, 1e-6))
            + self.rnd.n(0.0, scint_std_db, (count,))
        )
        z = torch.zeros(count)
        return ScattererCloud(
            x=x,
            y=y,
            z=z,
            vx=torch.zeros(count),
            vy=torch.zeros(count),
            vz=torch.zeros(count),
            rcs_dbsm=rcs,
            phase0=self.rnd.u(0.0, TAU, (count,)),
            object_id=torch.full((count,), -1, dtype=torch.long),
            class_id=torch.zeros(count, dtype=torch.long),
            is_static=torch.ones(count, dtype=torch.bool),
        )

    def _point_static(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, rcs: torch.Tensor) -> ScattererCloud:
        n = x.numel()
        return ScattererCloud(
            x=x.float(), y=y.float(), z=z.float(),
            vx=torch.zeros(n), vy=torch.zeros(n), vz=torch.zeros(n),
            rcs_dbsm=rcs.float(), phase0=self.rnd.u(0.0, TAU, (n,)),
            object_id=torch.full((n,), -1, dtype=torch.long),
            class_id=torch.zeros(n, dtype=torch.long),
            is_static=torch.ones(n, dtype=torch.bool),
        )

    def _labels_for_frame(
        self,
        objects: Sequence[RadarObject],
        clouds: Sequence[ScattererCloud],
        ego: EgoState,
        mode: LabelMode,
        snr_threshold_db: float = 0.0,
        moving_only: bool = False,
        time_s: float = 0.0,
    ) -> List[Dict[str, float | int | str | bool]]:
        out: List[Dict[str, float | int | str | bool]] = []
        for obj, cloud in zip(objects, clouds):
            if moving_only and obj.speed_mps <= 1e-6:
                continue
            if cloud.n == 0:
                continue
            rng_all, az_all, el_all, v_app_all, xr_all, yr_all = self.renderer._transform(cloud, ego)
            horizontal_all = torch.sqrt(xr_all.square() + yr_all.square())
            valid = (
                (rng_all >= self.spec.range_res_m * 0.5)
                & (rng_all < self.spec.max_range_m)
                & (az_all.abs() < math.pi / 2.0)
            )
            if not bool(valid.any()):
                continue
            rng = rng_all[valid]
            horizontal = horizontal_all[valid]
            az = az_all[valid]
            el = el_all[valid]
            v_app = v_app_all[valid]
            rcs = cloud.rcs_dbsm[valid]
            static = cloud.is_static[valid]
            pre_receiver_snr = (
                self.spec.ref_snr_db
                + (rcs - self.spec.ref_rcs_dbsm)
                - 40.0 * torch.log10(rng / self.spec.ref_range_m)
                + self.renderer._beam_gain_db(az, el)
                + torch.where(
                    static,
                    torch.tensor(self.calibration.static_offset_db),
                    torch.tensor(self.calibration.target_offset_db),
                )
            )
            snr = self.renderer.output_snr_db(
                pre_receiver_snr,
                rng / self.spec.range_res_m,
            )
            detectable = snr >= snr_threshold_db
            if not bool(detectable.any()):
                continue
            # Labels in all three public datasets use ground-plane range,
            # whereas the signal physics uses true 3-D slant range.
            cx, cy = obj.centre(time_s)
            dx, dy = cx - ego.x, cy - ego.y
            c, ss = math.cos(ego.heading_rad), math.sin(ego.heading_rad)
            cxr, cyr = dx * c - dy * ss, dx * ss + dy * c
            dvx, dvy = obj.vx - ego.vx, obj.vy - ego.vy
            cvxr = dvx * c - dvy * ss - ego.yaw_rate_radps * cyr
            cvyr = dvx * ss + dvy * c + ego.yaw_rate_radps * cxr
            centre_horizontal = math.hypot(cxr, cyr)
            centre_v_app = -(
                cxr * cvxr + cyr * cvyr
            ) / max(centre_horizontal, 1e-6)

            if mode == "centre":
                rr = torch.tensor(centre_horizontal)
                vv = torch.tensor(centre_v_app)
            elif mode == "power_centroid":
                weights = db_to_power(snr[detectable])
                rr = (weights * horizontal[detectable]).sum() / weights.sum().clamp_min(EPS)
                vv = torch.tensor(centre_v_app)
            elif mode == "nearest_face":
                rr = horizontal[detectable].min()
                vv = torch.tensor(centre_v_app)
            else:
                rrvals = horizontal[detectable]
                vvvals = v_app[detectable]
                rr = 0.5 * (rrvals.min() + rrvals.max())
                vv = 0.5 * (vvvals.min() + vvvals.max())
            # A visible face can remain in the map after an object-centre label
            # has left the annotated range.  Never emit an invalid centre label;
            # boundary fragments remain as unlabelled context, as in real data.
            if not 0.0 <= float(rr) < self.spec.max_range_m:
                continue
            out.append({
                "id": obj.object_id,
                "cls": obj.class_id,
                "name": obj.class_name,
                "range_bin": float(rr / self.spec.range_res_m),
                "doppler_bin": float(self.spec.doppler_bin(vv).item()),
                "range_m": float(rr),
                "radial_velocity_mps": float(vv),
                "moving": obj.speed_mps > 1e-6,
            })
        return out


class CarradaSimulator(BaseSimulator):
    def __init__(
        self,
        spec: RadarSpec = CARRADA_SPEC,
        scenario: CarradaScenario = CarradaScenario(),
        **kwargs,
    ):
        super().__init__(spec, **kwargs)
        self.sc = scenario

    def _objects(self) -> List[RadarObject]:
        if float(self.rnd.u(0, 1)) < self.sc.p_empty:
            return []
        n = 2 if float(self.rnd.u(0, 1)) < self.sc.two_object_probability else 1
        out = []
        for oid in range(n):
            cls = self.rnd.choice(self.sc.class_weights) + 1
            if cls == 1:
                out.append(self._make_object(oid, "pedestrian", 1, "pedestrian", self.sc.pedestrian_speed_mps,
                                             self.sc.initial_range_m, self.sc.azimuth_deg, (-4.0, 4.0), (0.5, 0.5, 1.8)))
            elif cls == 2:
                out.append(self._make_object(oid, "cyclist", 2, "bicycle", self.sc.cyclist_speed_mps,
                                             self.sc.initial_range_m, self.sc.azimuth_deg, (2.0, 4.0), (1.7, 0.6, 1.8)))
            else:
                out.append(self._make_object(oid, "car", 3, "vehicle", self.sc.car_speed_mps,
                                             self.sc.initial_range_m, self.sc.azimuth_deg, (10.0, 4.0), (4.5, 1.8, 1.5)))
        return out

    def _static(self) -> ScattererCloud:
        g = self._static_ground(
            self.sc.ground_scatterers,
            30.0,
            self.spec.max_range_m,
            self.sc.ground_sigma0_db,
            self.sc.ground_scint_db,
        )
        n = self.rnd.poisson(self.sc.poles_mean)
        if n == 0:
            return g
        p = self._point_static(
            self.rnd.u(-20.0, 20.0, (n,)),
            self.rnd.u(2.0, self.spec.max_range_m - 2.0, (n,)),
            self.rnd.u(0.5, 2.5, (n,)),
            self.rnd.n(*self.sc.pole_rcs_dbsm, (n,)),
        )
        return ScattererCloud.cat([g, p])

    def gen_sequence(self) -> Dict[str, object]:
        self._trajectory_rejections = 0
        static = self._static()
        objects = self._objects()
        frames: List[torch.Tensor] = []
        labels: List[List[Dict[str, object]]] = []
        for i in range(self.L):
            t = i * self.spec.frame_interval_s
            obj_clouds = [object_cloud(o, t, (0.0, 0.0)) for o in objects]
            cloud = ScattererCloud.cat([static, *obj_clouds])
            ego = EgoState()
            frames.append(self.renderer.render(cloud, ego))
            labels.append(self._labels_for_frame(
                objects,
                obj_clouds,
                ego,
                self.sc.label_mode,
                self.sc.label_snr_threshold_db,
                time_s=t,
            ))
        return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                "meta": {"sensor": self.spec.name, "physics": "coherent",
                         "trajectory_sampling_rejections": self._trajectory_rejections}}


class RaddetSimulator(BaseSimulator):
    SPEEDS = {
        "person": (0.5, 2.0), "bicycle": (2.5, 8.0), "car": (2.0, 13.0),
        "motorcycle": (3.0, 16.0), "bus": (2.0, 11.0), "truck": (2.0, 11.0),
    }
    MODELS = {"person": "pedestrian", "bicycle": "bicycle", "car": "vehicle",
              "motorcycle": "motorcycle", "bus": "vehicle", "truck": "vehicle"}
    SIZES = {"person": (0.5, 0.5, 1.8), "bicycle": (1.7, 0.6, 1.8), "car": (4.5, 1.8, 1.5),
             "motorcycle": (2.2, 0.8, 1.5), "bus": (12.0, 2.5, 3.2), "truck": (8.0, 2.5, 3.0)}
    RCS = {"person": (-4.0, 4.0), "bicycle": (2.0, 4.0), "car": (10.0, 4.0),
           "motorcycle": (3.0, 5.0), "bus": (20.0, 5.0), "truck": (20.0, 5.0)}

    def __init__(
        self,
        spec: RadarSpec = RADDET_SPEC,
        scenario: RaddetScenario = RaddetScenario(),
        **kwargs,
    ):
        super().__init__(spec, **kwargs)
        self.sc = scenario

    def _objects(self) -> List[RadarObject]:
        n = min(self.rnd.poisson(self.sc.objects_mean), 8)
        out = []
        for oid in range(n):
            idx = self.rnd.choice(self.sc.class_weights)
            name = self.sc.class_names[idx]
            out.append(self._make_object(
                oid, name, idx + 1, self.MODELS[name], self.SPEEDS[name], self.sc.initial_range_m,
                self.sc.azimuth_deg, self.RCS[name], self.SIZES[name]
            ))
        return out

    def _static(self) -> ScattererCloud:
        clouds = [self._static_ground(
            self.sc.ground_scatterers,
            30.0,
            self.spec.max_range_m,
            self.sc.ground_sigma0_db,
            self.sc.ground_scint_db,
        )]
        # Facades as broken lines, not perfectly continuous arcs.
        density = 2.0
        for side in (-1.0, 1.0):
            x0 = side * float(self.rnd.u(*self.sc.facade_offset_m))
            y = 1.0
            while y < self.spec.max_range_m:
                gap = float(self.rnd.u(2.0, 8.0))
                y += gap
                length = float(self.rnd.u(5.0, 20.0))
                y1 = min(y + length, self.spec.max_range_m)
                n = max(1, int((y1 - y) * density))
                ys = torch.linspace(y, y1, n)
                per = self.sc.facade_rcs_per_m_dbsm - 10.0 * math.log10(density)
                clouds.append(self._point_static(torch.full((n,), x0) + self.rnd.n(0, 0.05, (n,)), ys,
                                                 self.rnd.u(0.2, 2.5, (n,)), self.rnd.n(per, 4.0, (n,))))
                y = y1
        n_p = self.rnd.poisson(self.sc.poles_mean)
        if n_p:
            clouds.append(self._point_static(self.rnd.u(-15, 15, (n_p,)), self.rnd.u(2.0, max(2.1, self.spec.max_range_m - 2.0), (n_p,)),
                                             self.rnd.u(0.5, 3.0, (n_p,)), self.rnd.n(7.0, 4.0, (n_p,))))
        # Parked vehicles remain unlabelled static objects.
        n_parked = self.rnd.poisson(self.sc.parked_mean)
        for j in range(n_parked):
            o = self._make_object(10_000 + j, "parked_car", 3, "vehicle", (0.0, 0.0), (4.0, max(4.1, self.spec.max_range_m - 3.0)),
                                  (-70.0, 70.0), (10.0, 4.0), (4.5, 1.8, 1.5))
            o.speed_mps = 0.0
            clouds.append(object_cloud(o, 0.0, (0.0, 0.0)))
        return ScattererCloud.cat(clouds)

    def gen_sequence(self) -> Dict[str, object]:
        self._trajectory_rejections = 0
        static = self._static()
        objects = self._objects()
        frames: List[torch.Tensor] = []
        labels: List[List[Dict[str, object]]] = []
        for i in range(self.L):
            t = i * self.spec.frame_interval_s
            obj_clouds = [object_cloud(o, t, (0.0, 0.0)) for o in objects]
            frames.append(self.renderer.render(ScattererCloud.cat([static, *obj_clouds]), EgoState()))
            labels.append(self._labels_for_frame(
                objects,
                obj_clouds,
                EgoState(),
                self.sc.label_mode,
                self.sc.label_snr_threshold_db,
                time_s=t,
            ))
        return {"x": torch.stack(frames), "labels": labels, "classes": [o.class_id for o in objects],
                "meta": {"sensor": self.spec.name, "physics": "coherent",
                         "trajectory_sampling_rejections": self._trajectory_rejections}}


class RadialSimulator(BaseSimulator):
    def __init__(
        self,
        spec: RadarSpec = RADIAL_SPEC,
        scenario: RadialScenario = RadialScenario(),
        **kwargs,
    ):
        super().__init__(spec, **kwargs)
        self.sc = scenario

    def _segments(self, y0: float, y1: float, coverage: float) -> Iterable[Tuple[float, float]]:
        y = y0 + float(self.rnd.u(0.0, self.sc.gap_length_m[1]))
        while y < y1 and coverage > 0:
            length = float(self.rnd.u(*self.sc.segment_length_m))
            if float(self.rnd.u(0, 1)) < coverage:
                yield y, min(y + length, y1)
            y += length + float(self.rnd.u(*self.sc.gap_length_m))

    def _line_cloud(self, x0: float, a: float, b: float, rcs_per_m_db: float, z: float = 0.5) -> ScattererCloud:
        density = self.sc.structure_scatterers_per_m
        n = max(1, int((b - a) * density))
        y = torch.linspace(a, b, n) + self.rnd.u(0.0, 1.0 / density, (n,))
        per = rcs_per_m_db - 10.0 * math.log10(density)
        return self._point_static(torch.full((n,), x0) + self.rnd.n(0, 0.05, (n,)), y,
                                  torch.full((n,), z), self.rnd.n(per, 4.0, (n,)))

    def _scene(self, road: RoadType, half_width: float, ymax: float) -> Tuple[ScattererCloud, List[RadarObject]]:
        clouds: List[ScattererCloud] = [
            self._static_ground(
                self.sc.ground_scatterers,
                30.0,
                ymax,
                self.sc.ground_sigma0_db,
                self.sc.ground_scint_db,
            )
        ]
        parked: List[RadarObject] = []
        for side in (-1.0, 1.0):
            for a, b in self._segments(0.5, ymax, road.curb_coverage):
                clouds.append(self._line_cloud(side * half_width, a, b, -15.0, 0.15))
            if road.guardrail_coverage:
                off = half_width + float(self.rnd.u(0.5, 3.0))
                for a, b in self._segments(0.5, ymax, road.guardrail_coverage):
                    clouds.append(self._line_cloud(side * off, a, b, 0.0, 0.7))
            if road.facade_coverage:
                off = half_width + float(self.rnd.u(4.0, 14.0))
                for a, b in self._segments(0.5, ymax, road.facade_coverage):
                    clouds.append(self._line_cloud(side * off, a, b, -5.0, 1.0))
            for a, b in self._segments(3.0, ymax, road.parked_coverage):
                y = a + 2.5
                while y + 2.5 < b:
                    oid = 20_000 + len(parked)
                    o = self._make_object(oid, "parked_car", 1, "vehicle", (0.0, 0.0), (y, y),
                                          (0.0, 0.0), (10.0, 4.0), (4.5, 1.8, 1.5))
                    o.x0, o.y0, o.heading_rad, o.speed_mps = side * (half_width + 1.2), y, 0.0, 0.0
                    parked.append(o)
                    y += 5.5 + float(self.rnd.u(0.0, 2.0))
        n_trees = self.rnd.poisson(road.trees_per_100m * ymax / 100.0)
        for _ in range(n_trees):
            k = int(self.rnd.u(12, 30))
            side = -1.0 if float(self.rnd.u(0, 1)) < 0.5 else 1.0
            cx = side * float(self.rnd.u(half_width + 1.0, half_width + 12.0))
            cy = float(self.rnd.u(1.0, ymax))
            total = float(self.rnd.n(-5.0, 5.0))
            rcs = total - 10.0 * math.log10(k) + self.rnd.n(0.0, 4.0, (k,))
            clouds.append(self._point_static(cx + self.rnd.n(0, 1.0, (k,)), cy + self.rnd.n(0, 1.0, (k,)),
                                             self.rnd.u(0.0, 4.0, (k,)), rcs))
        n_poles = self.rnd.poisson(road.poles_per_100m * ymax / 100.0)
        if n_poles:
            side = torch.where(self.rnd.u(0, 1, (n_poles,)) < 0.5, -1.0, 1.0)
            clouds.append(self._point_static(side * (half_width + self.rnd.u(0.5, 3.0, (n_poles,))),
                                             self.rnd.u(1.0, ymax, (n_poles,)), self.rnd.u(0.5, 3.0, (n_poles,)),
                                             self.rnd.n(5.0, 4.0, (n_poles,))))
        # Parked vehicles are returned separately. Their visible faces must be
        # recomputed from the ego radar's position in every frame; freezing the
        # first-frame cloud would give incorrect self-shadowing as the car passes.
        return ScattererCloud.cat(clouds), parked

    def _radial_traffic_collides(self, obj: RadarObject, v_ego: float) -> bool:
        """Return whether a straight traffic path intersects the ego footprint.

        The radar origin is treated as the centre of the ego vehicle's front
        face.  A vehicle in another lane may pass close to the radar without
        being rejected.  A vehicle whose lateral footprint overlaps the ego is
        rejected only when its nearest longitudinal face enters the configured
        front safety margin during the generated sequence.
        """
        required_lateral = (
            0.5 * self.sc.ego_width_m
            + 0.5 * obj.width_m
            + self.sc.traffic_lateral_gap_m
        )
        if abs(obj.x0) >= required_lateral:
            return False
        duration = max(0.0, (self.L - 1) * self.spec.frame_interval_s)
        relative_y_end = obj.y0 + (obj.vy - v_ego) * duration
        nearest_centre_y = min(obj.y0, relative_y_end)
        nearest_face_y = nearest_centre_y - 0.5 * obj.length_m
        return nearest_face_y < self.sc.traffic_front_gap_m

    def _moving_vehicles(self, road: RoadType, half_width: float, v_ego: float) -> List[RadarObject]:
        n = min(self.rnd.poisson(self.sc.vehicles_per_frame), 8)
        out: List[RadarObject] = []
        rejected = 0
        for oid in range(n):
            kind = self.rnd.choice((0.80, 0.15, 0.05))
            name, size, rcs = (("car", (4.5, 1.8, 1.5), (10.0, 4.0)),
                               ("truck", (10.0, 2.5, 3.2), (20.0, 5.0)),
                               ("motorcycle", (2.2, 0.8, 1.5), (2.0, 5.0)))[kind]
            model = "motorcycle" if name == "motorcycle" else "vehicle"
            # Draw the traffic direction once.  Re-drawing it after a rejected
            # trajectory changes the requested oncoming fraction.
            oncoming = float(self.rnd.u(0, 1)) < road.p_oncoming
            o: Optional[RadarObject] = None
            for _ in range(self.max_object_sampling_attempts):
                if oncoming:
                    # Keep the oncoming footprint outside the ego footprint,
                    # while still permitting a physically ordinary close pass.
                    min_lateral = (
                        0.5 * self.sc.ego_width_m
                        + 0.5 * size[1]
                        + self.sc.traffic_lateral_gap_m
                    )
                    max_lateral = max(min_lateral + 0.1, 0.9 * half_width)
                    x = -float(self.rnd.u(min_lateral, max_lateral))
                    speed = float(self.rnd.u(*road.vehicle_speed_mps))
                    heading = math.pi
                else:
                    lane = float(self.rnd.u(0.35, 0.9)) * half_width
                    x = lane * float(self.rnd.u(-1.0, 1.0))
                    std = (
                        self.sc.traffic_speed_std_base_mps
                        + self.sc.traffic_speed_std_fraction * v_ego
                    )
                    speed = max(v_ego + float(self.rnd.n(0.0, std)), 0.0)
                    heading = 0.0
                y = float(self.rnd.u(8.0, self.spec.max_range_m - 10.0))
                # RADIal's published detection task has one foreground class:
                # vehicle. Keep the subtype in ``class_name`` but use class id 1.
                candidate = RadarObject(
                    oid,
                    name,
                    1,
                    model,
                    x,
                    y,
                    heading,
                    speed,
                    0.0,
                    *size,
                    gait_phase=0.0,
                )
                if not self._radial_traffic_collides(candidate, v_ego):
                    o = candidate
                    break
                rejected += 1
            if o is None:
                raise RuntimeError(
                    f"could not sample a non-colliding RADIal {name!r} trajectory after "
                    f"{self.max_object_sampling_attempts} attempts"
                )
            o.total_rcs_dbsm = float(self.rnd.n(*rcs))
            o.gait_phase = float(self.rnd.u(0, TAU))
            if model == "vehicle":
                o.template = _make_vehicle_template(o, self.rnd)
            else:
                m = 30
                o.template = {
                    "phase0": self.rnd.u(0, TAU, (m,)),
                    "scint_db": self.rnd.n(0, 2.5, (m,)),
                    "rim_theta0": (
                        torch.arange(12, dtype=torch.float32) * (TAU / 12.0)
                        + float(self.rnd.u(0.0, TAU))
                    ),
                }
            out.append(o)
        self._last_traffic_rejections = rejected
        return out

    def gen_sequence(self) -> Dict[str, object]:
        self._trajectory_rejections = 0
        road_name = self.sc.road_types[int(self.rnd.randint(len(self.sc.road_types)).item())]
        road = ROAD_TYPES[road_name]
        stopped = float(self.rnd.u(0, 1)) < road.p_stopped
        v_ego = 0.0 if stopped else float(self.rnd.u(*road.ego_speed_mps))
        half_width = float(self.rnd.u(*road.half_width_m))
        ymax = self.spec.max_range_m + v_ego * self.spec.frame_interval_s * self.L + 5.0
        static, parked = self._scene(road, half_width, ymax)
        moving = self._moving_vehicles(road, half_width, v_ego)
        frames: List[torch.Tensor] = []
        labels: List[List[Dict[str, object]]] = []
        for i in range(self.L):
            t = i * self.spec.frame_interval_s
            ego = EgoState(x=0.0, y=v_ego * t, heading_rad=0.0, vx=0.0, vy=v_ego)
            clouds = [object_cloud(o, t, (ego.x, ego.y)) for o in moving]
            parked_clouds = [object_cloud(o, 0.0, (ego.x, ego.y)) for o in parked]
            frames.append(
                self.renderer.render(
                    ScattererCloud.cat([static, *parked_clouds, *clouds]),
                    ego,
                )
            )
            label_objects: List[RadarObject] = list(moving)
            label_clouds: List[ScattererCloud] = list(clouds)
            if self.sc.label_parked_vehicles:
                label_objects.extend(parked)
                label_clouds.extend(parked_clouds)
            labels.append(self._labels_for_frame(
                label_objects,
                label_clouds,
                ego,
                self.sc.label_mode,
                snr_threshold_db=0.0,
                moving_only=not self.sc.label_stationary_traffic,
                time_s=t,
            ))
        oncoming_count = sum(
            abs(obj.heading_rad - math.pi) < 1e-6 for obj in moving
        )
        return {"x": torch.stack(frames), "labels": labels, "ego_speed": v_ego, "road_type": road_name,
                "meta": {"sensor": self.spec.name, "physics": "coherent_ddma",
                         "parked_objects": len(parked),
                         "moving_traffic": len(moving),
                         "oncoming_traffic": int(oncoming_count),
                         "traffic_sampling_rejections": int(
                             getattr(self, "_last_traffic_rejections", 0)
                         ),
                         "static_object_sampling_rejections": self._trajectory_rejections,
                         "stationary_traffic_labelled": self.sc.label_stationary_traffic,
                         "parked_vehicles_labelled": self.sc.label_parked_vehicles}}


# Compatibility names used by the existing repository.
SceneSimulator = RadialSimulator
TrackScenario = CarradaScenario
StreetScenario = RaddetScenario
Scenario = RadialScenario
DDMA_OFFSETS = RADIAL_DDMA_OFFSETS


def CarradaSpec(**changes: object) -> RadarSpec:
    """Return the CARRADA sensor specification, optionally with replacements."""
    return dataclasses.replace(CARRADA_SPEC, **changes)


def RaddetSpec(**changes: object) -> RadarSpec:
    """Return the RADDet sensor specification, optionally with replacements."""
    return dataclasses.replace(RADDET_SPEC, **changes)


def RadialSpec(**changes: object) -> RadarSpec:
    """Return the RADIal sensor specification, optionally with replacements."""
    return dataclasses.replace(RADIAL_SPEC, **changes)


def validate_output(
    output: Mapping[str, object],
    spec: RadarSpec,
    *,
    seq_len: Optional[int] = None,
) -> bool:
    """Validate the public simulator contract and raise a useful error on failure."""
    if "x" not in output or "labels" not in output:
        raise ValueError("simulator output must contain 'x' and 'labels'")
    x = output["x"]
    if not isinstance(x, torch.Tensor):
        raise TypeError("output['x'] must be a torch.Tensor")
    expected_tail = (spec.n_range, spec.n_doppler)
    if x.ndim != 3 or tuple(x.shape[1:]) != expected_tail:
        raise ValueError(
            f"output['x'] must have shape [L, {spec.n_range}, {spec.n_doppler}], "
            f"got {tuple(x.shape)}"
        )
    if seq_len is not None and x.shape[0] != seq_len:
        raise ValueError(f"expected {seq_len} frames, got {x.shape[0]}")
    if x.is_complex() or not x.dtype.is_floating_point:
        raise TypeError("output['x'] must contain real floating-point dB power")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("output['x'] contains NaN or infinity")

    labels = output["labels"]
    if not isinstance(labels, (list, tuple)) or len(labels) != x.shape[0]:
        raise ValueError("output['labels'] must contain one list per frame")
    for frame_index, frame_labels in enumerate(labels):
        if not isinstance(frame_labels, (list, tuple)):
            raise TypeError(f"labels for frame {frame_index} must be a list")
        seen_ids: set[int] = set()
        for label_index, label in enumerate(frame_labels):
            if not isinstance(label, Mapping):
                raise TypeError(
                    f"label {label_index} in frame {frame_index} must be a mapping"
                )
            missing = {"id", "cls", "range_bin", "doppler_bin"} - set(label)
            if missing:
                raise ValueError(
                    f"label {label_index} in frame {frame_index} is missing {sorted(missing)}"
                )
            try:
                object_id = int(label["id"])
                class_id = int(label["cls"])
                range_bin = float(label["range_bin"])
                doppler_bin = float(label["doppler_bin"])
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"label {label_index} in frame {frame_index} has non-numeric fields"
                ) from exc
            if object_id in seen_ids:
                raise ValueError(f"duplicate object id {object_id} in frame {frame_index}")
            seen_ids.add(object_id)
            if class_id < 1:
                raise ValueError(f"class id must be positive, got {class_id}")
            if not math.isfinite(range_bin) or not 0.0 <= range_bin < spec.n_range:
                raise ValueError(
                    f"range_bin {range_bin} is outside [0, {spec.n_range})"
                )
            if not math.isfinite(doppler_bin) or not 0.0 <= doppler_bin < spec.n_doppler:
                raise ValueError(
                    f"doppler_bin {doppler_bin} is outside [0, {spec.n_doppler})"
                )
            if "range_m" in label:
                range_m = float(label["range_m"])
                if not math.isfinite(range_m) or not 0.0 <= range_m < spec.max_range_m:
                    raise ValueError(f"invalid physical range {range_m}")
            if "radial_velocity_mps" in label:
                velocity = float(label["radial_velocity_mps"])
                if not math.isfinite(velocity):
                    raise ValueError("radial velocity must be finite")
    return True


def self_test() -> Dict[str, bool]:
    """Fast deterministic checks covering physics, objects, labels, and grids."""
    checks: Dict[str, bool] = {}

    # Window responses agree with direct FFTs for fractional-bin tones.
    n, b = 64, 11.37
    k = torch.arange(n)
    for kind in ("hamming", "rect"):
        w = window(n, kind)
        x = torch.exp(1j * TAU * b * k / n) * w
        direct = torch.fft.fft(x) / w.sum()
        analytic = window_dft_response(torch.arange(n) - b, n, kind)
        checks[f"{kind}_window_kernel"] = bool(
            torch.allclose(direct, analytic, atol=2e-5, rtol=2e-5)
        )

    # End-to-end one-tone check: analogue range response is applied to the tone
    # before ADC mean removal, and its DC correction is not filtered a second time.
    mini_spec = RadarSpec(
        name="mean-removal-test",
        fc_hz=77e9,
        n_range=16,
        n_doppler=12,
        range_res_m=1.0,
        velocity_res_mps=1.0,
        frame_interval_s=0.1,
        n_rx=1,
        n_tx=1,
        zero_doppler_bin=0,
        tx_scheme="tdm",
        range_window="hamming",
        doppler_window="hann",
        max_range_m=15.9,
        approaching_bin_sign=1,
        ref_rcs_dbsm=0.0,
        ref_range_m=5.0,
        ref_snr_db=0.0,
        radar_height_m=0.0,
        azimuth_half_power_deg=90.0,
        elevation_half_power_deg=90.0,
        highpass_corner_m=4.0,
        remove_adc_mean=True,
    )
    mini_cfg = RenderConfig(
        range_radius=None,
        doppler_radius=None,
        thermal_noise_power_per_channel=0.0,
        noise_mode="rd",
    )
    mini_renderer = CoherentRDRenderer(mini_spec, mini_cfg)
    tone_cloud = ScattererCloud(
        x=torch.tensor([0.0]),
        y=torch.tensor([3.37]),
        z=torch.tensor([0.0]),
        vx=torch.tensor([0.0]),
        vy=torch.tensor([-4.21]),
        vz=torch.tensor([0.0]),
        rcs_dbsm=torch.tensor([0.0]),
        phase0=torch.tensor([0.7]),
        object_id=torch.tensor([1]),
        class_id=torch.tensor([1]),
        is_static=torch.tensor([False]),
    )
    rb_t, db_t, _, amp_t, phase_t = mini_renderer._effective_returns(
        tone_cloud, EgoState()
    )
    rn = torch.arange(mini_spec.n_range, dtype=torch.float32)[:, None]
    dn = torch.arange(mini_spec.n_doppler, dtype=torch.float32)[None, :]
    adc = amp_t[0] * torch.exp(
        1j
        * (
            phase_t[0]
            + TAU * rb_t[0] * rn / mini_spec.n_range
            + TAU * db_t[0] * dn / mini_spec.n_doppler
        )
    )
    adc = adc - adc.mean()
    wr = window(mini_spec.n_range, mini_spec.range_window)[:, None]
    wd = window(mini_spec.n_doppler, mini_spec.doppler_window)[None, :]
    explicit = torch.fft.fft2(adc * wr * wd) / float(wr.sum() * wd.sum())
    expected_power = explicit.abs().square().clamp_min(EPS)
    rendered_power = db_to_power(mini_renderer.render(tone_cloud))
    checks["receiver_filter_before_mean_removal"] = bool(
        torch.allclose(rendered_power, expected_power, atol=2e-5, rtol=2e-4)
    )

    # Float32 wraparound must never emit a Doppler coordinate equal to n_doppler.
    edge_v = torch.tensor([1e-12, 1e-8, -1e-12, -1e-8, 0.0])
    edge_bins = RADIAL_SPEC.doppler_bin(edge_v)
    checks["doppler_bounds"] = bool(
        ((edge_bins >= 0.0) & (edge_bins < RADIAL_SPEC.n_doppler)).all()
    )

    # Deterministic non-empty scenes exercise object, label, and render paths.
    cfg = RenderConfig(
        range_radius=2,
        doppler_radius=2,
        batch_size=512,
        noise_mode="rd",
    )
    carrada_sc = dataclasses.replace(
        CarradaScenario(),
        ground_scatterers=20,
        poles_mean=0.0,
        p_empty=0.0,
        two_object_probability=0.0,
        class_weights=(0.0, 0.0, 1.0),
        initial_range_m=(20.0, 25.0),
    )
    out_a = CarradaSimulator(
        scenario=carrada_sc, seq_len=2, seed=3, render_config=cfg
    ).gen_sequence()
    out_b = CarradaSimulator(
        scenario=carrada_sc, seq_len=2, seed=3, render_config=cfg
    ).gen_sequence()
    checks["deterministic_nonempty"] = bool(torch.equal(out_a["x"], out_b["x"]))
    checks["carrada_nonempty"] = bool(any(out_a["labels"]))
    checks["carrada_contract"] = validate_output(out_a, CARRADA_SPEC, seq_len=2)

    raddet_sc = dataclasses.replace(
        RaddetScenario(),
        ground_scatterers=20,
        poles_mean=0.0,
        parked_mean=0.0,
        objects_mean=6.0,
        initial_range_m=(20.0, 35.0),
    )
    raddet_out = RaddetSimulator(
        scenario=raddet_sc, seq_len=2, seed=5, render_config=cfg
    ).gen_sequence()
    checks["raddet_nonempty"] = bool(any(raddet_out["labels"]))
    checks["raddet_contract"] = validate_output(
        raddet_out, RADDET_SPEC, seq_len=2
    )

    radial_sc = dataclasses.replace(
        RadialScenario(),
        road_types=("city",),
        ground_scatterers=20,
        vehicles_per_frame=4.0,
    )
    radial_out = RadialSimulator(
        scenario=radial_sc, seq_len=1, seed=4, render_config=cfg
    ).gen_sequence()
    checks["radial_nonempty"] = bool(any(radial_out["labels"]))
    checks["radial_contract"] = validate_output(
        radial_out, RADIAL_SPEC, seq_len=1
    )
    checks["finite"] = bool(
        torch.isfinite(out_a["x"]).all()
        and torch.isfinite(raddet_out["x"]).all()
        and torch.isfinite(radial_out["x"]).all()
    )

    # A single exact-bin RADIal target must create the declared DDMA replicas.
    ddma_spec = dataclasses.replace(
        RADIAL_SPEC,
        remove_adc_mean=False,
        highpass_corner_m=None,
        lowpass_edge_fraction=None,
    )
    ddma_renderer = CoherentRDRenderer(
        ddma_spec,
        RenderConfig(
            range_radius=2,
            doppler_radius=2,
            thermal_noise_power_per_channel=0.0,
            noise_mode="rd",
        ),
    )
    target_range = 20.0
    ddma_cloud = ScattererCloud(
        x=torch.tensor([0.0]),
        y=torch.tensor([target_range]),
        z=torch.tensor([ddma_spec.radar_height_m]),
        vx=torch.tensor([0.0]),
        vy=torch.tensor([0.0]),
        vz=torch.tensor([0.0]),
        rcs_dbsm=torch.tensor([ddma_spec.ref_rcs_dbsm]),
        phase0=torch.tensor([0.0]),
        object_id=torch.tensor([1]),
        class_id=torch.tensor([1]),
        is_static=torch.tensor([False]),
    )
    ddma_map = ddma_renderer.render(ddma_cloud)
    target_row = int(round(target_range / ddma_spec.range_res_m))
    measured_offsets = sorted(
        torch.topk(ddma_map[target_row], ddma_spec.n_tx).indices.tolist()
    )
    checks["ddma_replica_locations"] = measured_offsets == sorted(
        ddma_spec.ddma_offsets
    )

    # Stress label bounds and actual body-scatterer clearance without expensive
    # full rendering.  This catches the two failures hidden by the old empty tests.
    labels_ok = True
    clearance_ok = True
    for seed in range(60):
        sim = RaddetSimulator(seed=seed)
        objects = sim._objects()
        for frame in range(sim.L):
            t = frame * sim.spec.frame_interval_s
            clouds = [object_cloud(o, t, (0.0, 0.0)) for o in objects]
            frame_labels = sim._labels_for_frame(
                objects,
                clouds,
                EgoState(),
                sim.sc.label_mode,
                sim.sc.label_snr_threshold_db,
                time_s=t,
            )
            for label in frame_labels:
                labels_ok = labels_ok and (
                    0.0 <= float(label["range_bin"]) < sim.spec.n_range
                    and 0.0 <= float(label["doppler_bin"]) < sim.spec.n_doppler
                )
            for cloud in clouds:
                if cloud.n:
                    horizontal = torch.sqrt(cloud.x.square() + cloud.y.square())
                    clearance_ok = clearance_ok and bool(
                        (horizontal >= sim.object_clearance_m - 1e-5).all()
                    )
    checks["raddet_label_bounds_60_seeds"] = labels_ok
    checks["object_clearance_60_seeds"] = clearance_ok

    # Stationary traffic is a vehicle and can be labelled; parked-car policy is
    # deliberately a separate empirical setting in RadialScenario.
    stationary_sim = RadialSimulator(
        scenario=dataclasses.replace(
            RadialScenario(), ground_scatterers=0, label_stationary_traffic=True
        ),
        seq_len=1,
        seed=9,
        render_config=cfg,
    )
    stationary = stationary_sim._make_object(
        1,
        "car",
        1,
        "vehicle",
        (0.0, 0.0),
        (20.0, 20.1),
        (0.0, 0.0),
        (10.0, 0.0),
        (4.5, 1.8, 1.5),
    )
    stationary_cloud = object_cloud(stationary, 0.0, (0.0, 0.0))
    stationary_labels = stationary_sim._labels_for_frame(
        [stationary],
        [stationary_cloud],
        EgoState(),
        stationary_sim.sc.label_mode,
        moving_only=False,
    )
    checks["stationary_vehicle_label_path"] = len(stationary_labels) == 1

    # A row-median DC-notch fill must have the Gamma variation produced by
    # summing independent complex receiver channels, not arbitrary log-normal
    # jitter.  The median is normalized to one and CV is 1/sqrt(C).
    gamma_renderer = CoherentRDRenderer(
        CARRADA_SPEC,
        RenderConfig(noise_mode="rd"),
        generator=torch.Generator().manual_seed(17),
    )
    gamma_jitter = gamma_renderer._summed_channel_power_jitter((20_000,)).cpu()
    measured_cv = float(gamma_jitter.std(unbiased=False) / gamma_jitter.mean())
    checks["dc_notch_gamma_statistics"] = (
        abs(float(gamma_jitter.median()) - 1.0) < 0.03
        and abs(measured_cv - 1.0 / math.sqrt(CARRADA_SPEC.n_channels)) < 0.03
    )

    # Label visibility follows the same receiver/ADC-noise chain as rendering.
    # A near-range tone that is visible without the high-pass must disappear
    # when attenuation pushes it below the post-ADC SNR threshold.
    label_range = 0.6
    label_rcs = 40.0 * math.log10(label_range)
    label_obj = RadarObject(
        1, "test", 1, "vehicle", 0.0, label_range, 0.0, 0.0,
        label_rcs, 0.2, 0.2, 0.2,
    )
    label_cloud = ScattererCloud(
        x=torch.tensor([0.0]),
        y=torch.tensor([label_range]),
        z=torch.tensor([0.0]),
        vx=torch.tensor([0.0]),
        vy=torch.tensor([0.0]),
        vz=torch.tensor([0.0]),
        rcs_dbsm=torch.tensor([label_rcs]),
        phase0=torch.tensor([0.0]),
        object_id=torch.tensor([1]),
        class_id=torch.tensor([1]),
        is_static=torch.tensor([False]),
    )
    label_spec_base = dataclasses.replace(
        CARRADA_SPEC,
        name="label-filter-test",
        ref_range_m=1.0,
        ref_rcs_dbsm=0.0,
        ref_snr_db=0.0,
        radar_height_m=0.0,
        remove_adc_mean=False,
    )
    label_cfg = RenderConfig(noise_mode="rd")
    no_filter_sim = CarradaSimulator(
        spec=dataclasses.replace(label_spec_base, highpass_corner_m=None),
        seq_len=1,
        seed=1,
        render_config=label_cfg,
    )
    filtered_sim = CarradaSimulator(
        spec=dataclasses.replace(label_spec_base, highpass_corner_m=4.0),
        seq_len=1,
        seed=1,
        render_config=label_cfg,
    )
    labels_without_filter = no_filter_sim._labels_for_frame(
        [label_obj], [label_cloud], EgoState(), "nearest_face",
        snr_threshold_db=-5.0,
    )
    labels_with_filter = filtered_sim._labels_for_frame(
        [label_obj], [label_cloud], EgoState(), "nearest_face",
        snr_threshold_db=-5.0,
    )
    checks["label_visibility_uses_receiver_filter"] = (
        len(labels_without_filter) == 1 and len(labels_with_filter) == 0
    )

    # RADIal uses a moving ego radar.  Adjacent-lane passes are valid even when
    # the centre range becomes small; only paths intersecting the ego footprint
    # are rejected.
    traffic_sim = RadialSimulator(seq_len=8, seed=23, render_config=cfg)
    adjacent_x = (
        0.5 * traffic_sim.sc.ego_width_m
        + 0.5 * 1.8
        + traffic_sim.sc.traffic_lateral_gap_m
        + 0.1
    )
    crossing_adjacent = RadarObject(
        1, "car", 1, "vehicle", adjacent_x, 8.0, math.pi, 20.0,
        10.0, 4.5, 1.8, 1.5,
    )
    crossing_same_lane = dataclasses.replace(crossing_adjacent, x0=0.0)
    overtaken_adjacent = dataclasses.replace(
        crossing_adjacent, heading_rad=0.0, speed_mps=0.0
    )
    checks["radial_adjacent_pass_allowed"] = (
        not traffic_sim._radial_traffic_collides(crossing_adjacent, 20.0)
        and not traffic_sim._radial_traffic_collides(overtaken_adjacent, 20.0)
    )
    checks["radial_same_lane_collision_rejected"] = traffic_sim._radial_traffic_collides(
        crossing_same_lane, 20.0
    )

    # Direction is sampled once per object, so collision retries must not alter
    # the requested road-type oncoming fraction.  This deterministic sweep also
    # requires close passes to remain present and every accepted path collision-free.
    traffic_distribution_ok = True
    traffic_sc = dataclasses.replace(
        RadialScenario(), vehicles_per_frame=4.0, ground_scatterers=0
    )
    for road_index, (road_name, road) in enumerate(ROAD_TYPES.items()):
        total = 0
        oncoming = 0
        close_passes = 0
        for seed in range(200):
            sim = RadialSimulator(
                scenario=traffic_sc,
                seq_len=8,
                seed=10_000 * (road_index + 1) + seed,
                render_config=cfg,
            )
            half_width = float(sim.rnd.u(*road.half_width_m))
            ego_speed = float(sim.rnd.u(*road.ego_speed_mps))
            vehicles = sim._moving_vehicles(road, half_width, ego_speed)
            for vehicle in vehicles:
                total += 1
                is_oncoming = abs(vehicle.heading_rad - math.pi) < 1e-6
                oncoming += int(is_oncoming)
                min_range = sim._minimum_relative_centre_range(
                    vehicle, ego_vy=ego_speed
                )
                close_passes += int(min_range < 4.0)
                traffic_distribution_ok = traffic_distribution_ok and not (
                    sim._radial_traffic_collides(vehicle, ego_speed)
                )
                if is_oncoming:
                    min_lateral = (
                        0.5 * sim.sc.ego_width_m
                        + 0.5 * vehicle.width_m
                        + sim.sc.traffic_lateral_gap_m
                    )
                    traffic_distribution_ok = traffic_distribution_ok and (
                        abs(vehicle.x0) >= min_lateral - 1e-6
                    )
        share = oncoming / max(total, 1)
        traffic_distribution_ok = traffic_distribution_ok and (
            abs(share - road.p_oncoming) < 0.05 and close_passes > 0
        )
    checks["radial_traffic_distribution"] = traffic_distribution_ok

    # Tensor-bearing clouds use identity equality instead of dataclass fieldwise
    # equality, which is undefined for multi-element tensors.
    cloud_a = ScattererCloud.empty()
    cloud_b = ScattererCloud.empty()
    checks["scatterer_identity_equality"] = (cloud_a == cloud_a) and not (
        cloud_a == cloud_b
    )
    return checks


if __name__ == "__main__":
    result = self_test()
    for name, ok in result.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    if not all(result.values()):
        raise SystemExit(1)
