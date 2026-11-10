"""Application configuration (all defaults in one place)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .templates import TemplateGenConfig

DEFAULT_WORDS = ["YES", "NO", "HELP", "WATER", "STOP", "PAIN", "MORE", "BATHROOM"]


@dataclass
class DisplayConfig:
    past_s: float = 4.0            # seconds shown left of the NOW cursor
    future_s: float = 12.0         # seconds of upcoming target shown right of the cursor
    fps: int = 60
    theme: str = "dark"            # "dark" | "light"
    y_label: str = "Relative tidal volume"
    units: str = "L"
    practice_gap_s: float = 2.5    # rest between repetitions in Training
    practice_lead_s: float = 2.0   # delay before the pattern reaches the cursor after START/RESTART


@dataclass
class AcquisitionConfig:
    source: str = "sim"            # "sim" | "serial"
    sim_mode: str = "follow"       # "follow" | "spontaneous" | "keyboard"
    port: str = ""
    baud: int = 115200
    spiro_signal: str = "volume"   # "volume" (device outputs volume) | "flow" (integrated here)
    columns: str = "timestamp,spiro,ecg,emg"
    time_scale: float = 1.0        # multiply device timestamps by this to get seconds (0.001 for ms)
    use_host_time: bool = False    # ignore device timestamps; stamp samples on arrival
    auto_zero: bool = True         # track end-expiratory level so resting volume sits at 0
    nominal_fs: float = 500.0
    device_protocol: str = 'csv'  # 'csv' | 'breathcomm_r4' (identity and Stop command)


@dataclass
class ExperimentConfig:
    reps_per_word: int = 10
    order: str = "block"           # "block" | "shuffle"
    seed: Optional[int] = None
    countdown_s: int = 3
    go_s: float = 0.7
    post_roll_s: float = 1.0
    iti_s: float = 3.0
    show_match: bool = False
    show_feedback: bool = True     # False = hide the green spirometer trace


@dataclass
class CalibrationConfig:
    duration_s: float = 60.0


@dataclass
class AppConfig:
    participant_id: str = "P001"
    words: list = field(default_factory=lambda: list(DEFAULT_WORDS))
    data_root: str = str(Path(__file__).resolve().parent.parent / "data")
    display: DisplayConfig = field(default_factory=DisplayConfig)
    acq: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    templates: TemplateGenConfig = field(default_factory=TemplateGenConfig)

    def to_dict(self):
        return asdict(self)
