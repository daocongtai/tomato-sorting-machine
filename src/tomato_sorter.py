"""
Tomato sorting vision application with four rule-based classes.

"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque

import cv2
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
from ultralytics import YOLO

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except ImportError as error:
    DeepSort = None
    DEEP_SORT_IMPORT_ERROR = error
else:
    DEEP_SORT_IMPORT_ERROR = None

try:
    import snap7
    from snap7.util import set_int
except ImportError as error:
    snap7 = None
    set_int = None
    SNAP7_IMPORT_ERROR = error
else:
    SNAP7_IMPORT_ERROR = None


@dataclass(frozen=True)
class VisionConfig:
    # Use an integer such as 0 or 1 for a live camera. Use a full string path
    # to process a previously recorded video.
    input_source: str | int = 0
    camera_width: int = 1920
    camera_height: int = 1080
    model_path: str = "best.pt"
    yolo_tomato_class_id: int = 0
    yolo_confidence: float = 0.35

    # OpenCV hue values range from 0 to 179.
    # Calibration from the 2026-09-20 conveyor video: ripe red tomatoes reach
    # H=15 under the current warm lighting. Treating H=13..15 as yellow made
    # otherwise ripe tomatoes become permanently UNRIPE after only two frames.
    red_1_low: tuple[int, int, int] = (0, 70, 45)
    red_1_high: tuple[int, int, int] = (15, 255, 255)
    red_2_low: tuple[int, int, int] = (170, 70, 45)
    red_2_high: tuple[int, int, int] = (179, 255, 255)
    yellow_low: tuple[int, int, int] = (16, 60, 45)
    yellow_high: tuple[int, int, int] = (35, 255, 255)
    green_low: tuple[int, int, int] = (36, 45, 35)
    green_high: tuple[int, int, int] = (90, 255, 255)

    # A yellow tomato is treated as unripe as requested.
    yellow_ratio_min: float = 0.08
    green_ratio_min: float = 0.12
    red_ratio_min: float = 0.40
    # A stronger red requirement is used only to latch the ripe state. Once a
    # tracked tomato satisfies it for several frames, a paler face exposed by
    # rotation cannot change the fruit back to UNRIPE.
    ripe_latch_red_ratio_min: float = 0.60
    ripe_confirm_frames: int = 3
    unripe_confirm_frames: int = 2

    # Starting value for 1920 x 1080 images at the planned camera position.
    # Recalibrate this value from measured samples on the real machine.
    # The first verified small ripe tomato in the supplied 1920 x 1080 video
    # measured about 72,000-74,000 px. Keep the threshold above that value.
    small_area_px: float = 80_000.0
    area_history_length: int = 15

    # Bruise detection uses LAB chroma difference inside the central portion
    # of the fruit. This rejects gradual edge shadows that caused every red
    # tomato in the supplied video to be classified as bruised.
    bruise_core_distance_ratio: float = 0.42
    # Brown or faded damage can be only slightly darker and closer in colour
    # to the healthy tomato surface than a black bruise. These three values
    # deliberately admit those lighter brown regions; the area filters below
    # still prevent tiny specks from making the whole fruit BRUISED.
    bruise_chroma_distance_min: float = 28.0
    bruise_value_max: int = 235
    bruise_reference_value_margin: int = 8
    # Ignore minor black specks. A fruit becomes bruised only when at least
    # one spot is substantial and the combined damaged area is also large
    # relative to the visible fruit surface.
    bruise_min_spot_area_px: float = 250.0
    bruise_largest_spot_area_px: float = 600.0
    bruise_total_area_px: float = 1_000.0
    bruise_area_ratio_min: float = 0.012
    bruise_min_circularity: float = 0.40
    bruise_min_solidity: float = 0.75
    bruise_min_aspect_ratio: float = 0.40
    bruise_max_aspect_ratio: float = 2.50
    # The size and ratio filters above already reject minor specks. Therefore
    # one clearly qualified view is enough; the bruised state is then latched
    # while the tomato rotates and the damaged face disappears.
    bruise_confirm_frames: int = 1

    # DeepSORT combines Kalman motion prediction with a MobileNet appearance
    # embedding. At 10 FPS, max_age=15 keeps an ID for about 1.5 seconds when
    # YOLO temporarily loses a rotating or partially occluded tomato.
    deep_sort_max_age: int = 15
    deep_sort_n_init: int = 3
    deep_sort_max_cosine_distance: float = 0.40
    deep_sort_nn_budget: int = 50
    deep_sort_use_gpu: bool = False
    # In the supplied camera view tomatoes enter from the left and travel to
    # the right. Do not allocate a public number while a fruit is still only
    # partly visible at the left image edge; early partial boxes are the main
    # cause of one physical tomato consuming two consecutive numbers.
    id_assignment_line_ratio: float = 0.15
    public_id_min_hits: int = 2
    counting_line_ratio: float = 0.83

    # Siemens S7-1200 communication matching the supplied DB1 ladder:
    # DBX0.0 run, DBX0.1 man, DBX0.2 chain conveyor, DBX0.3 belt,
    # DBX0.4..0.6 servo test commands, and DBW2 tomato type.
    plc_enabled: bool = True
    plc_ip: str = "192.168.0.1"
    plc_rack: int = 0
    plc_slot: int = 1
    plc_db_number: int = 1
    plc_control_byte_offset: int = 0
    plc_type_word_offset: int = 2
    plc_poll_interval_ms: int = 50
    plc_reconnect_interval_s: float = 2.0

    # Tracking text is drawn on the full 1920 x 1080 frame and then reduced
    # to the 480 x 320 camera panel, so it must be deliberately large.
    overlay_font_scale: float = 1.35
    overlay_font_thickness: int = 3
    overlay_text_padding: int = 8

    # Two videos are stored for each recording session. The raw file can be
    # reprocessed after tuning the algorithm; the annotated file shows the
    # IDs, classes, areas, and counting line seen by the operator.
    recording_directory: str = r"C:\Users\CONG TAI\Desktop\video"
    recording_fps: float = 10.0
    auto_start_recording: bool = True


CONFIG = VisionConfig()

CLASS_RIPE = "ripe"
CLASS_RIPE_SMALL = "ripe small"
CLASS_UNRIPE = "unripe"
CLASS_BRUISED = "bruised"

PLC_TYPE_CODES = {
    CLASS_RIPE_SMALL: 1,
    CLASS_RIPE: 2,
    CLASS_UNRIPE: 3,
    CLASS_BRUISED: 4,
}

PLC_RUN_BIT = 0
PLC_MANUAL_BIT = 1
PLC_CHAIN_BIT = 2
PLC_BELT_BIT = 3
PLC_SERVO1_BIT = 4
PLC_SERVO2_BIT = 5
PLC_SERVO3_BIT = 6

# OpenCV uses BGR, not RGB.
CLASS_COLORS = {
    CLASS_RIPE: (255, 0, 0),
    CLASS_RIPE_SMALL: (255, 0, 0),
    CLASS_UNRIPE: (0, 255, 0),
    CLASS_BRUISED: (0, 0, 255),
}


class PLCTomatoSender:
    """Control DB1 and send one tomato type whenever DBW2 is free."""

    def __init__(self) -> None:
        self.enabled = CONFIG.plc_enabled and snap7 is not None
        self.client = snap7.client.Client() if self.enabled else None
        self.queue: Deque[tuple[int, str]] = deque()
        self.current_item: tuple[int, str] | None = None
        self.next_connect_attempt = 0.0
        self.last_error = ""
        self.control_byte = 0
        self.type_word = 0
        self.loai = 0

        if CONFIG.plc_enabled and snap7 is None:
            self.last_error = f"python-snap7 import failed: {SNAP7_IMPORT_ERROR}"
            print(
                f"PLC disabled: {self.last_error}. Install with: "
                "python -m pip install python-snap7"
            )

    @property
    def connected(self) -> bool:
        if self.client is None:
            return False
        try:
            return bool(self.client.get_connected())
        except Exception:
            return False

    @property
    def pending_count(self) -> int:
        return len(self.queue) + int(self.current_item is not None)

    def enqueue(self, tomato_id: int, class_name: str) -> None:
        if class_name not in PLC_TYPE_CODES:
            raise ValueError(f"Unsupported tomato class: {class_name}")
        self.queue.append((int(tomato_id), class_name))
        print(
            f"PLC queued tomato #{tomato_id}: {class_name} "
            f"(pending={self.pending_count})"
        )

    def _connect(self) -> None:
        if self.client is None or self.connected:
            return
        now = time.monotonic()
        if now < self.next_connect_attempt:
            return
        self.next_connect_attempt = now + CONFIG.plc_reconnect_interval_s
        try:
            self.client.connect(
                CONFIG.plc_ip,
                CONFIG.plc_rack,
                CONFIG.plc_slot,
            )
            if self.connected:
                self.last_error = ""
                print(f"PLC connected: {CONFIG.plc_ip}")
        except Exception as error:
            self.last_error = str(error)
            print(f"PLC connection failed: {error}")

    def _disconnect_after_error(self, error: Exception) -> None:
        self.last_error = str(error)
        print(f"PLC communication error: {error}")
        if self.client is not None:
            try:
                self.client.disconnect()
            except Exception:
                pass
        self.next_connect_attempt = (
            time.monotonic() + CONFIG.plc_reconnect_interval_s
        )

    def _write_byte(self, offset: int, value: int) -> None:
        assert self.client is not None
        self.client.db_write(
            CONFIG.plc_db_number,
            offset,
            bytearray([int(value) & 0xFF]),
        )

    def _read_byte(self, offset: int) -> int:
        assert self.client is not None
        data = self.client.db_read(CONFIG.plc_db_number, offset, 1)
        return int(data[0])

    def _read_word(self, offset: int) -> int:
        assert self.client is not None
        data = self.client.db_read(CONFIG.plc_db_number, offset, 2)
        return int.from_bytes(data, byteorder="big", signed=True)

    @staticmethod
    def _set_bit(value: int, bit: int, enabled: bool) -> int:
        if enabled:
            return value | (1 << bit)
        return value & ~(1 << bit)

    def _write_control(self, value: int) -> bool:
        if not self.connected:
            print("PLC command ignored: PLC is not connected")
            return False
        try:
            self._write_byte(CONFIG.plc_control_byte_offset, value)
            self.control_byte = value & 0xFF
            return True
        except Exception as error:
            self._disconnect_after_error(error)
            return False

    def start_auto(self) -> bool:
        # Clearing all manual bits before RUN guarantees that START always
        # enters automatic mode, as required by the interface specification.
        return self._write_control(1 << PLC_RUN_BIT)

    def stop_machine(self) -> bool:
        return self._write_control(0)

    def start_manual(self) -> bool:
        value = (1 << PLC_RUN_BIT) | (1 << PLC_MANUAL_BIT)
        return self._write_control(value)

    def set_manual_command(self, bit: int, enabled: bool) -> bool:
        if not self.connected:
            print("Manual command ignored: PLC is not connected")
            return False
        try:
            current = self._read_byte(CONFIG.plc_control_byte_offset)
            manual_ready = bool(current & (1 << PLC_RUN_BIT)) and bool(
                current & (1 << PLC_MANUAL_BIT)
            )
            if not manual_ready:
                print("Manual command ignored: select MAN mode first")
                return False
            updated = self._set_bit(current, bit, enabled)
            return self._write_control(updated)
        except Exception as error:
            self._disconnect_after_error(error)
            return False

    def service(self) -> None:
        """Poll DB1 and send the next queued type only after DBW2 becomes 0."""
        if not self.enabled:
            return
        if not self.connected:
            self._connect()
            return

        try:
            self.control_byte = self._read_byte(CONFIG.plc_control_byte_offset)
            self.type_word = self._read_word(CONFIG.plc_type_word_offset)
            automatic_running = bool(
                self.control_byte & (1 << PLC_RUN_BIT)
            ) and not bool(self.control_byte & (1 << PLC_MANUAL_BIT))

            if self.current_item is not None and self.type_word == 0:
                tomato_id, class_name = self.current_item
                print(f"PLC completed tomato #{tomato_id}: {class_name}")
                self.current_item = None

            if (
                self.current_item is None
                and self.queue
                and self.type_word == 0
                and automatic_running
            ):
                tomato_id, class_name = self.queue[0]
                self.loai = PLC_TYPE_CODES[class_name]

                # Read DB1.DBB0..DBB3, place the signed INT product code at
                # DBW2, then write the complete four-byte image back to DB1.
                # The read-modify-write keeps the RUN/MAN/manual command bits
                # in DBB0 unchanged while the product type is updated.
                if self.loai > 0:
                    assert self.client is not None
                    assert set_int is not None
                    reading = self.client.db_read(
                        CONFIG.plc_db_number,
                        0,
                        4,
                    )
                    print(
                        f"PLC DB1 before write: {list(reading)} | "
                        f"requested type={self.loai}"
                    )
                    set_int(
                        reading,
                        CONFIG.plc_type_word_offset,
                        self.loai,
                    )
                    self.client.db_write(
                        CONFIG.plc_db_number,
                        0,
                        reading,
                    )
                    verification = self.client.db_read(
                        CONFIG.plc_db_number,
                        0,
                        4,
                    )
                    verified_type = int.from_bytes(
                        verification[2:4],
                        byteorder="big",
                        signed=True,
                    )
                    print(
                        f"PLC DB1 after write: {list(verification)} | "
                        f"DBW2={verified_type}"
                    )

                self.current_item = self.queue.popleft()
                self.type_word = self.loai
                print(
                    f"PLC sending tomato #{tomato_id}: {class_name} "
                    f"(code={self.loai})"
                )
                self.loai = 0
        except Exception as error:
            self._disconnect_after_error(error)

    def clear_pending_types(self) -> None:
        self.queue.clear()

    def close(self) -> None:
        if self.connected:
            try:
                # Leave the physical machine in STOP when the application exits.
                self._write_byte(CONFIG.plc_control_byte_offset, 0)
                assert self.client is not None
                self.client.disconnect()
            except Exception:
                pass


class SessionVideoRecorder:
    """Save synchronized raw and annotated videos for one test session."""

    def __init__(self) -> None:
        self.active = False
        self.raw_writer: cv2.VideoWriter | None = None
        self.annotated_writer: cv2.VideoWriter | None = None
        self.raw_path: Path | None = None
        self.annotated_path: Path | None = None
        self.frame_size: tuple[int, int] | None = None
        self.started_at = 0.0
        self.frames_written = 0

    def start(self) -> tuple[Path, Path]:
        if self.active:
            assert self.raw_path is not None
            assert self.annotated_path is not None
            return self.raw_path, self.annotated_path

        output_directory = Path(CONFIG.recording_directory).resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.raw_path = output_directory / f"tomato_run_{timestamp}_raw.mp4"
        self.annotated_path = (
            output_directory / f"tomato_run_{timestamp}_annotated.mp4"
        )
        self.raw_writer = None
        self.annotated_writer = None
        self.frame_size = None
        self.started_at = time.monotonic()
        self.frames_written = 0
        self.active = True
        return self.raw_path, self.annotated_path

    def _open_writers(self, frame: np.ndarray) -> None:
        if self.raw_path is None or self.annotated_path is None:
            raise RuntimeError("Recording paths have not been initialized.")

        frame_height, frame_width = frame.shape[:2]
        self.frame_size = (frame_width, frame_height)
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw_writer = cv2.VideoWriter(
            str(self.raw_path),
            codec,
            CONFIG.recording_fps,
            self.frame_size,
        )
        self.annotated_writer = cv2.VideoWriter(
            str(self.annotated_path),
            codec,
            CONFIG.recording_fps,
            self.frame_size,
        )

        if not self.raw_writer.isOpened() or not self.annotated_writer.isOpened():
            self.stop()
            raise RuntimeError(
                "Cannot create MP4 video files. Check the recording folder "
                "permissions and OpenCV codec support."
            )

    def write(self, raw_frame: np.ndarray, annotated_frame: np.ndarray) -> None:
        if not self.active:
            return
        if self.raw_writer is None or self.annotated_writer is None:
            self._open_writers(raw_frame)

        assert self.raw_writer is not None
        assert self.annotated_writer is not None
        assert self.frame_size is not None

        if (raw_frame.shape[1], raw_frame.shape[0]) != self.frame_size:
            raw_frame = cv2.resize(raw_frame, self.frame_size)
        if (annotated_frame.shape[1], annotated_frame.shape[0]) != self.frame_size:
            annotated_frame = cv2.resize(annotated_frame, self.frame_size)

        # VideoWriter uses a fixed frame rate. Duplicating the latest frame
        # when inference is slow keeps the saved duration close to real time.
        elapsed = max(0.0, time.monotonic() - self.started_at)
        target_frame_count = max(1, int(elapsed * CONFIG.recording_fps) + 1)
        while self.frames_written < target_frame_count:
            self.raw_writer.write(raw_frame)
            self.annotated_writer.write(annotated_frame)
            self.frames_written += 1

    def stop(self) -> tuple[Path | None, Path | None]:
        if self.raw_writer is not None:
            self.raw_writer.release()
        if self.annotated_writer is not None:
            self.annotated_writer.release()
        self.raw_writer = None
        self.annotated_writer = None
        self.frame_size = None
        self.active = False
        return self.raw_path, self.annotated_path


@dataclass
class YoloDetection:
    bbox: tuple[int, int, int, int]
    confidence: float


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    centroid: tuple[int, int]
    confidence: float
    area_px: float
    red_ratio: float
    yellow_ratio: float
    green_ratio: float
    bruise_area_px: float
    bruise_spot_count: int
    bruised_now: bool


@dataclass
class TomatoTrack:
    track_id: str
    display_id: int | None = None
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    centroid: tuple[int, int] = (0, 0)
    previous_centroid_x: int | None = None
    hit_frames: int = 0
    missed_frames: int = 0
    counted: bool = False
    confidence: float = 0.0
    bruised_ever: bool = False
    bruise_votes: int = 0
    ripe_ever: bool = False
    ripe_votes: int = 0
    unripe_ever: bool = False
    unripe_votes: int = 0
    area_history: Deque[float] = field(
        default_factory=lambda: deque(maxlen=CONFIG.area_history_length)
    )
    red_history: Deque[float] = field(
        default_factory=lambda: deque(maxlen=CONFIG.area_history_length)
    )
    yellow_history: Deque[float] = field(
        default_factory=lambda: deque(maxlen=CONFIG.area_history_length)
    )
    green_history: Deque[float] = field(
        default_factory=lambda: deque(maxlen=CONFIG.area_history_length)
    )
    bruise_area_history: Deque[float] = field(
        default_factory=lambda: deque(maxlen=CONFIG.area_history_length)
    )

    def update(self, detection: Detection) -> None:
        if self.hit_frames > 0:
            self.previous_centroid_x = self.centroid[0]
        self.bbox = detection.bbox
        self.centroid = detection.centroid
        self.hit_frames += 1
        self.missed_frames = 0
        self.confidence = detection.confidence
        self.area_history.append(detection.area_px)
        self.red_history.append(detection.red_ratio)
        self.yellow_history.append(detection.yellow_ratio)
        self.green_history.append(detection.green_ratio)
        self.bruise_area_history.append(detection.bruise_area_px)

        # Dark surface damage has priority for every tomato color. A green or
        # yellow tomato with a confirmed black spot is therefore also bruised.
        if detection.bruised_now:
            self.bruise_votes += 1
        else:
            self.bruise_votes = max(0, self.bruise_votes - 1)

        # Bruised status is latched after repeated evidence. Once True, it
        # never becomes False for the lifetime of this tracked tomato.
        if self.bruise_votes >= CONFIG.bruise_confirm_frames:
            self.bruised_ever = True

        # Require several clearly red views before latching ripeness. This is
        # deliberately stricter than the normal red_ratio_min threshold so a
        # yellow tomato with only a small red patch is not locked as ripe.
        ripe_evidence = (
            detection.red_ratio >= CONFIG.ripe_latch_red_ratio_min
            and detection.yellow_ratio < CONFIG.yellow_ratio_min
            and detection.green_ratio < CONFIG.green_ratio_min
        )
        if ripe_evidence:
            self.ripe_votes += 1
        else:
            self.ripe_votes = max(0, self.ripe_votes - 1)

        if self.ripe_votes >= CONFIG.ripe_confirm_frames:
            self.ripe_ever = True

        unripe_evidence = (
            detection.yellow_ratio >= CONFIG.yellow_ratio_min
            or detection.green_ratio >= CONFIG.green_ratio_min
        )
        if unripe_evidence:
            self.unripe_votes += 1
        else:
            self.unripe_votes = max(0, self.unripe_votes - 1)

        if self.unripe_votes >= CONFIG.unripe_confirm_frames:
            self.unripe_ever = True

    @property
    def average_area_px(self) -> float:
        if not self.area_history:
            return 0.0
        return float(np.mean(self.area_history))

    @property
    def maximum_bruise_area_px(self) -> float:
        return max(self.bruise_area_history, default=0.0)

    @staticmethod
    def _mean(values: Deque[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    def classification(self) -> str:
        average_red = self._mean(self.red_history)
        average_yellow = self._mean(self.yellow_history)
        average_green = self._mean(self.green_history)

        if self.bruised_ever:
            return CLASS_BRUISED

        # A confirmed ripe surface remains ripe while the same DeepSORT ID
        # rotates to a paler face. Size is still decided from average area.
        if self.ripe_ever:
            if self.average_area_px < CONFIG.small_area_px:
                return CLASS_RIPE_SMALL
            return CLASS_RIPE

        if (
            self.unripe_ever
            or average_yellow >= CONFIG.yellow_ratio_min
            or average_green >= CONFIG.green_ratio_min
            or average_red < CONFIG.red_ratio_min
        ):
            return CLASS_UNRIPE

        if self.average_area_px < CONFIG.small_area_px:
            return CLASS_RIPE_SMALL

        return CLASS_RIPE


class DeepSortTomatoTracker:
    """DeepSORT IDs plus per-tomato colour, size, and bruise history."""

    def __init__(self) -> None:
        if DeepSort is None:
            raise RuntimeError(
                "DeepSORT could not be imported. Actual Python error: "
                f"{DEEP_SORT_IMPORT_ERROR}. In the same Python environment "
                "used by this Run configuration, run: python -m pip install "
                "deep-sort-realtime. If the actual error names another "
                "module, install or repair that module in the same interpreter."
            )
        self.backend = self._create_backend()
        self.next_display_id = 1
        self.tracks: dict[str, TomatoTrack] = {}

    @staticmethod
    def _create_backend():
        assert DeepSort is not None
        return DeepSort(
            max_age=CONFIG.deep_sort_max_age,
            n_init=CONFIG.deep_sort_n_init,
            max_cosine_distance=CONFIG.deep_sort_max_cosine_distance,
            nn_budget=CONFIG.deep_sort_nn_budget,
            embedder="mobilenet",
            half=False,
            bgr=True,
            embedder_gpu=CONFIG.deep_sort_use_gpu,
        )

    def reset(self) -> None:
        # Rebuilding is the public and implementation-independent way to clear
        # Kalman states, appearance galleries, and the DeepSORT ID counter.
        self.backend = self._create_backend()
        self.next_display_id = 1
        self.tracks.clear()

    def assign_display_ids(self, frame_width: int) -> None:
        """Give public numbers after a left-entering fruit is fully visible."""
        assignment_x = frame_width * CONFIG.id_assignment_line_ratio
        candidates = [
            track
            for track in self.tracks.values()
            if track.display_id is None
            and track.missed_frames == 0
            and track.hit_frames >= CONFIG.public_id_min_hits
            and track.centroid[0] >= assignment_x
        ]
        # The conveyor moves left to right. If several candidates become
        # eligible together, the rightmost one entered first and receives the
        # lower public number.
        candidates.sort(key=lambda track: track.centroid[0], reverse=True)
        for track in candidates:
            track.display_id = self.next_display_id
            self.next_display_id += 1

    @staticmethod
    def _deep_sort_input(
        detections: list[YoloDetection],
    ) -> list[tuple[list[float], float, str]]:
        output: list[tuple[list[float], float, str]] = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            output.append(
                (
                    [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    float(detection.confidence),
                    "tomato",
                )
            )
        return output

    @staticmethod
    def _current_bbox(deep_track) -> tuple[int, int, int, int] | None:
        # orig=True uses the current YOLO box rather than a Kalman-predicted
        # box whenever this track has a detection in the current frame.
        bounds = deep_track.to_ltrb(orig=True)
        if bounds is None:
            return None
        x1, y1, x2, y2 = [int(round(float(value))) for value in bounds]
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def update(
        self,
        detections: list[YoloDetection],
        frame: np.ndarray,
    ) -> dict[str, TomatoTrack]:
        deep_tracks = self.backend.update_tracks(
            self._deep_sort_input(detections),
            frame=frame,
        )

        live_ids: set[str] = set()
        updated_ids: set[str] = set()

        for deep_track in deep_tracks:
            deep_id = str(deep_track.track_id)
            live_ids.add(deep_id)

            # Tentative tracks are deliberately ignored. DeepSORT promotes a
            # track only after n_init consecutive detections.
            if not deep_track.is_confirmed() or deep_track.time_since_update > 0:
                continue

            bbox = self._current_bbox(deep_track)
            if bbox is None:
                continue
            detection_confidence = deep_track.get_det_conf()
            features = extract_tomato_features(
                frame,
                bbox,
                confidence=(
                    float(detection_confidence)
                    if detection_confidence is not None
                    else 0.0
                ),
            )
            if features is None:
                continue

            tomato_track = self.tracks.get(deep_id)
            if tomato_track is None:
                tomato_track = TomatoTrack(track_id=deep_id)
                self.tracks[deep_id] = tomato_track
            tomato_track.update(features)
            updated_ids.add(deep_id)

        # Preserve classification history while DeepSORT is predicting a
        # temporarily missing fruit, but do not display or measure it.
        for deep_id, tomato_track in self.tracks.items():
            if deep_id not in updated_ids:
                tomato_track.missed_frames += 1

        # DeepSORT omits a deleted track from its returned live track list.
        for deep_id in list(self.tracks):
            if deep_id not in live_ids:
                del self.tracks[deep_id]

        return self.tracks


def hsv_mask(
    hsv: np.ndarray,
    low: tuple[int, int, int],
    high: tuple[int, int, int],
) -> np.ndarray:
    return cv2.inRange(
        hsv,
        np.array(low, dtype=np.uint8),
        np.array(high, dtype=np.uint8),
    )


def compact_number(value: float) -> str:
    """Format pixel values compactly, for example 101500 -> 101.5K."""
    if abs(value) >= 1_000:
        number = f"{value / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{number}K"
    return f"{value:.0f}"


def extract_tomato_features(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    confidence: float = 0.0,
) -> Detection | None:
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, frame_width - 1))
    y1 = max(0, min(y1, frame_height - 1))
    x2 = max(x1 + 1, min(x2, frame_width))
    y2 = max(y1 + 1, min(y2, frame_height))

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red_mask = cv2.bitwise_or(
        hsv_mask(hsv, CONFIG.red_1_low, CONFIG.red_1_high),
        hsv_mask(hsv, CONFIG.red_2_low, CONFIG.red_2_high),
    )
    yellow_mask = hsv_mask(hsv, CONFIG.yellow_low, CONFIG.yellow_high)
    green_mask = hsv_mask(hsv, CONFIG.green_low, CONFIG.green_high)

    color_mask = cv2.bitwise_or(red_mask, yellow_mask)
    color_mask = cv2.bitwise_or(color_mask, green_mask)
    color_mask = cv2.morphologyEx(
        color_mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )
    color_mask = cv2.morphologyEx(
        color_mask,
        cv2.MORPH_CLOSE,
        np.ones((11, 11), dtype=np.uint8),
    )

    contours, _ = cv2.findContours(
        color_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    fruit_mask = np.zeros(color_mask.shape, dtype=np.uint8)
    if contours:
        fruit_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(fruit_mask, [fruit_contour], -1, 255, thickness=-1)
        fruit_area = float(cv2.contourArea(fruit_contour))
    else:
        # Fallback for unusual lighting: approximate the fruit by an ellipse
        # inside the YOLO bounding box so the tracker can remain active.
        roi_height, roi_width = roi.shape[:2]
        cv2.ellipse(
            fruit_mask,
            (roi_width // 2, roi_height // 2),
            (max(1, roi_width // 2 - 2), max(1, roi_height // 2 - 2)),
            0,
            0,
            360,
            255,
            thickness=-1,
        )
        fruit_area = float(cv2.countNonZero(fruit_mask))

    mask_pixel_count = max(1, cv2.countNonZero(fruit_mask))
    red_ratio = cv2.countNonZero(cv2.bitwise_and(red_mask, fruit_mask)) / mask_pixel_count
    yellow_ratio = (
        cv2.countNonZero(cv2.bitwise_and(yellow_mask, fruit_mask))
        / mask_pixel_count
    )
    green_ratio = (
        cv2.countNonZero(cv2.bitwise_and(green_mask, fruit_mask))
        / mask_pixel_count
    )

    # Inspect only the central portion of the tomato. Gradual shadows at the
    # outer edge of the fruit were the main source of false bruised results.
    distance_to_edge = cv2.distanceTransform(fruit_mask, cv2.DIST_L2, 5)
    central_limit = float(distance_to_edge.max()) * CONFIG.bruise_core_distance_ratio
    central_mask = np.where(
        distance_to_edge >= central_limit,
        255,
        0,
    ).astype(np.uint8)

    # Build a healthy surface reference from well-lit red, yellow, or green
    # pixels. This allows the same black-spot test to be used on unripe fruit.
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    healthy_color_mask = cv2.bitwise_or(red_mask, yellow_mask)
    healthy_color_mask = cv2.bitwise_or(healthy_color_mask, green_mask)
    reference_mask = (
        (healthy_color_mask > 0)
        & (hsv[:, :, 2] >= 100)
        & (central_mask > 0)
    )
    if np.count_nonzero(reference_mask) >= 20:
        reference_a = float(np.median(lab[:, :, 1][reference_mask]))
        reference_b = float(np.median(lab[:, :, 2][reference_mask]))
        chroma_difference = np.sqrt(
            (lab[:, :, 1] - reference_a) ** 2
            + (lab[:, :, 2] - reference_b) ** 2
        )
        value_channel = hsv[:, :, 2]
        reference_value = float(np.median(value_channel[reference_mask]))
        maximum_spot_value = min(
            CONFIG.bruise_value_max,
            reference_value - CONFIG.bruise_reference_value_margin,
        )
        spot_mask = np.where(
            (chroma_difference >= CONFIG.bruise_chroma_distance_min)
            & (value_channel <= maximum_spot_value)
            & (central_mask > 0),
            255,
            0,
        ).astype(np.uint8)
        spot_mask = cv2.morphologyEx(
            spot_mask,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
        )
        spot_mask = cv2.morphologyEx(
            spot_mask,
            cv2.MORPH_CLOSE,
            np.ones((5, 5), dtype=np.uint8),
        )
    else:
        spot_mask = np.zeros(fruit_mask.shape, dtype=np.uint8)

    spot_contours, _ = cv2.findContours(
        spot_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    accepted_spot_areas: list[float] = []
    for contour in spot_contours:
        area = float(cv2.contourArea(contour))
        if area < CONFIG.bruise_min_spot_area_px:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        circularity = 4.0 * np.pi * area / max(perimeter * perimeter, 1.0)
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = area / max(hull_area, 1.0)
        _, _, spot_width, spot_height = cv2.boundingRect(contour)
        aspect_ratio = spot_width / max(spot_height, 1)
        compact_enough = (
            circularity >= CONFIG.bruise_min_circularity
            and solidity >= CONFIG.bruise_min_solidity
            and CONFIG.bruise_min_aspect_ratio
            <= aspect_ratio
            <= CONFIG.bruise_max_aspect_ratio
        )
        if compact_enough:
            accepted_spot_areas.append(area)

    bruise_area = float(sum(accepted_spot_areas))
    largest_spot_area = max(accepted_spot_areas, default=0.0)
    bruise_ratio = bruise_area / max(1.0, fruit_area)
    bruised_now = (
        bool(accepted_spot_areas)
        and largest_spot_area >= CONFIG.bruise_largest_spot_area_px
        and bruise_area >= CONFIG.bruise_total_area_px
        and bruise_ratio >= CONFIG.bruise_area_ratio_min
    )

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    return Detection(
        bbox=(x1, y1, x2, y2),
        centroid=(center_x, center_y),
        confidence=confidence,
        area_px=fruit_area,
        red_ratio=red_ratio,
        yellow_ratio=yellow_ratio,
        green_ratio=green_ratio,
        bruise_area_px=bruise_area,
        bruise_spot_count=len(accepted_spot_areas),
        bruised_now=bruised_now,
    )


class TomatoSortingWindow(QtWidgets.QDialog):
    """Four-class vision logic presented in the original fixed-layout UI."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Tomato Sorting Machine")
        self.resize(1297, 822)

        model_path = Path(CONFIG.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {model_path.resolve()}")

        self.model = YOLO(str(model_path))

        source = CONFIG.input_source
        self.input_is_file = isinstance(source, str)
        self.input_path: Path | None = None
        if self.input_is_file:
            input_path = Path(str(source))
            if not input_path.suffix and input_path.with_suffix(".mp4").exists():
                input_path = input_path.with_suffix(".mp4")
            if not input_path.exists():
                raise FileNotFoundError(f"Input video not found: {input_path}")
            self.input_path = input_path
            self.capture = cv2.VideoCapture(str(input_path))
        else:
            self.capture = cv2.VideoCapture(int(source))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.camera_width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.camera_height)

        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open input source: {source}")

        self.tracker = DeepSortTomatoTracker()
        self.recorder = SessionVideoRecorder()
        self.plc_sender = PLCTomatoSender()
        self._manual_transition_requested = False
        self.counts = {
            CLASS_RIPE: 0,
            CLASS_RIPE_SMALL: 0,
            CLASS_UNRIPE: 0,
            CLASS_BRUISED: 0,
        }

        self._build_original_ui()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.process_frame)
        self.timer.start(30)
        self.plc_timer = QtCore.QTimer(self)
        self.plc_timer.timeout.connect(self._service_plc)
        self.plc_timer.start(CONFIG.plc_poll_interval_ms)
        self._set_running_status(False)

        if CONFIG.auto_start_recording:
            self._begin_recording()

    @staticmethod
    def _font(point_size: int, bold: bool = True) -> QtGui.QFont:
        font = QtGui.QFont("Times New Roman", point_size)
        font.setBold(bold)
        return font

    def _make_label(
        self,
        name: str,
        rectangle: tuple[int, int, int, int],
        text: str = "",
        point_size: int = 11,
        background: str | None = None,
        foreground: str | None = None,
        centered: bool = False,
    ) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(parent=self)
        label.setObjectName(name)
        label.setGeometry(QtCore.QRect(*rectangle))
        label.setFont(self._font(point_size))
        label.setText(text)
        if centered:
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        styles = []
        if background:
            styles.append(f"background-color: {background}")
        if foreground:
            styles.append(f"color: {foreground}")
        if styles:
            label.setStyleSheet("; ".join(styles) + ";")
        return label

    def _make_button(
        self,
        name: str,
        rectangle: tuple[int, int, int, int],
        text: str,
        background: str,
        point_size: int,
    ) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(parent=self)
        button.setObjectName(name)
        button.setGeometry(QtCore.QRect(*rectangle))
        button.setFont(self._font(point_size))
        button.setText(text)
        button.setStyleSheet(f"background-color: {background};")
        return button

    def _build_original_ui(self) -> None:
        self.labelLogo = self._make_label("labelLogo", (10, 10, 111, 91))
        self.labelLogo.setStyleSheet("image: url(./logo.png);")
        self.labelCam = self._make_label(
            "labelCam", (20, 170, 480, 320), background="rgb(0, 0, 0)"
        )
        self.labelCam.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.camera_label = self.labelCam

        self.label = self._make_label(
            "label",
            (300, 10, 761, 51),
            "DESIGN OF TOMATO SORTING MACHINE",
            28,
            centered=True,
        )
        self.label_2 = self._make_label(
            "label_2",
            (300, 60, 761, 51),
            "USING AI COMPUTER VISION",
            28,
            centered=True,
        )

        yellow = "rgb(255, 255, 127)"
        white = "rgb(255, 255, 255)"
        self.label_3 = self._make_label(
            "label_3", (20, 132, 481, 41), "CAMERA", 22, yellow, centered=True
        )
        self.label_5 = self._make_label(
            "label_5", (530, 130, 751, 41), "PLC STATUS", 22, yellow, centered=True
        )
        self.label_6 = self._make_label(
            "label_6",
            (20, 520, 481, 41),
            "OBJECT PARAMETERS",
            22,
            yellow,
            centered=True,
        )
        self.label_7 = self._make_label(
            "label_7", (530, 520, 751, 41), "PRODUCTS", 22, yellow, centered=True
        )

        self.labelKT = self._make_label(
            "labelKT", (20, 560, 481, 61), "SIZE:", 16, white
        )
        self.labelLoai = self._make_label(
            "labelLoai", (20, 620, 481, 61), "TOMATO TYPE:", 16, white
        )

        self.labelDem1 = self._make_label(
            "labelDem1", (530, 560, 751, 41), "", 16, white
        )
        self.labelDem4 = self._make_label(
            "labelDem4", (530, 600, 751, 41), "", 16, white
        )
        self.labelDem2 = self._make_label(
            "labelDem2", (530, 640, 751, 41), "", 16, white
        )
        self.labelDem3 = self._make_label(
            "labelDem3", (530, 680, 751, 41), "", 16, white
        )
        self.count_labels = {
            CLASS_RIPE: self.labelDem1,
            CLASS_RIPE_SMALL: self.labelDem4,
            CLASS_UNRIPE: self.labelDem2,
            CLASS_BRUISED: self.labelDem3,
        }
        self._refresh_count_labels()

        indicator_style = "background-color: rgb(0, 0, 0); color: rgb(0, 255, 0);"
        self.labelStop = self._make_label(
            "labelStop", (550, 200, 61, 51), "STOP", 11, centered=True
        )
        self.labelRun = self._make_label(
            "labelRun", (660, 200, 61, 51), "RUN", 11, centered=True
        )
        self.labelAuto = self._make_label(
            "labelAuto", (770, 200, 61, 51), "AUTO", 11, centered=True
        )
        self.labelMan = self._make_label(
            "labelMan", (880, 200, 61, 51), "MAN", 11, centered=True
        )
        self.labelS1 = self._make_label(
            "labelS1", (990, 200, 61, 51), "S1", 11, centered=True
        )
        self.labelS2 = self._make_label(
            "labelS2", (1100, 200, 61, 51), "S2", 11, centered=True
        )
        self.labelS3 = self._make_label(
            "labelS3", (1210, 200, 61, 51), "S3", 11, centered=True
        )
        for indicator in (
            self.labelStop,
            self.labelRun,
            self.labelAuto,
            self.labelMan,
            self.labelS1,
            self.labelS2,
            self.labelS3,
        ):
            indicator.setStyleSheet(indicator_style)

        self.pushButtonStart = self._make_button(
            "pushButtonStart", (530, 280, 151, 61), "START", "rgb(0, 255, 0)", 18
        )
        self.pushButtonStop = self._make_button(
            "pushButtonStop", (680, 280, 151, 61), "STOP", "rgb(255, 0, 0)", 18
        )
        self.pushButtonAuto = self._make_button(
            "pushButtonAuto", (830, 280, 151, 61), "AUTO", "rgb(0, 170, 127)", 18
        )
        self.pushButtonMan = self._make_button(
            "pushButtonMan", (980, 280, 151, 61), "MAN", "rgb(85, 255, 255)", 18
        )
        self.pushButtonReset = self._make_button(
            "pushButtonReset", (1130, 280, 151, 61), "RESET", "rgb(170, 170, 255)", 18
        )
        self.pushButtonXT = self._make_button(
            "pushButtonXT", (530, 350, 151, 61), "CHAIN CONVEYOR", "rgb(255, 170, 127)", 11
        )
        self.pushButtonBT = self._make_button(
            "pushButtonBT", (680, 350, 151, 61), "CONVEYOR BELT", "rgb(255, 170, 127)", 11
        )
        self.pushButtonSV1 = self._make_button(
            "pushButtonSV1", (830, 350, 151, 61), "SERVO 1", "rgb(255, 170, 127)", 11
        )
        self.pushButtonSV2 = self._make_button(
            "pushButtonSV2", (980, 350, 151, 61), "SERVO 2", "rgb(255, 170, 127)", 11
        )
        self.pushButtonSV3 = self._make_button(
            "pushButtonSV3", (1130, 350, 151, 61), "SERVO 3", "rgb(255, 170, 127)", 11
        )

        self.manual_buttons = {
            PLC_CHAIN_BIT: self.pushButtonXT,
            PLC_BELT_BIT: self.pushButtonBT,
            PLC_SERVO1_BIT: self.pushButtonSV1,
            PLC_SERVO2_BIT: self.pushButtonSV2,
            PLC_SERVO3_BIT: self.pushButtonSV3,
        }
        for bit, button in self.manual_buttons.items():
            button.setCheckable(True)
            button.setEnabled(False)
            button.toggled.connect(
                lambda checked, command_bit=bit: self._manual_command_toggled(
                    command_bit,
                    checked,
                )
            )

        self.pushButtonStart.clicked.connect(self.start_processing)
        self.pushButtonStop.clicked.connect(self.stop_processing)
        self.pushButtonReset.clicked.connect(self.reset_statistics)
        self.pushButtonAuto.clicked.connect(self.select_auto_mode)
        self.pushButtonMan.clicked.connect(self.select_manual_mode)

        self.label_18 = self._make_label(
            "label_18",
            (400, 740, 491, 21),
            "SUPERVISOR: Phd. PHAM PHUONG TUNG",
            14,
            centered=True,
        )
        self.label_19 = self._make_label(
            "label_19",
            (400, 770, 491, 21),
            "DAO CONG TAI - 2053409",
            12,
            centered=True,
        )
        self._set_mode(True)

    def _set_mode(self, automatic: bool) -> None:
        active = "background-color: rgb(0, 0, 0); color: rgb(0, 255, 0);"
        inactive = "background-color: rgb(0, 0, 0); color: rgb(100, 100, 100);"
        self.labelAuto.setStyleSheet(active if automatic else inactive)
        self.labelMan.setStyleSheet(inactive if automatic else active)

    def _set_running_status(self, running: bool) -> None:
        active = "background-color: rgb(0, 0, 0); color: rgb(0, 255, 0);"
        inactive = "background-color: rgb(0, 0, 0); color: rgb(100, 100, 100);"
        self.labelRun.setStyleSheet(active if running else inactive)
        self.labelStop.setStyleSheet(inactive if running else active)

    @staticmethod
    def _set_binary_indicator(label: QtWidgets.QLabel, active: bool) -> None:
        active_style = (
            "background-color: rgb(0, 0, 0); color: rgb(0, 255, 0);"
        )
        inactive_style = (
            "background-color: rgb(0, 0, 0); color: rgb(100, 100, 100);"
        )
        label.setStyleSheet(active_style if active else inactive_style)

    def _set_manual_buttons_enabled(self, enabled: bool) -> None:
        for button in self.manual_buttons.values():
            button.setEnabled(enabled)

    def _sync_manual_buttons(self, control_byte: int) -> None:
        for bit, button in self.manual_buttons.items():
            checked = bool(control_byte & (1 << bit))
            if button.isChecked() != checked:
                button.blockSignals(True)
                button.setChecked(checked)
                button.blockSignals(False)

    def _manual_command_toggled(self, bit: int, enabled: bool) -> None:
        if self.plc_sender.set_manual_command(bit, enabled):
            return

        # Restore the switch to the last state actually read from the PLC.
        button = self.manual_buttons[bit]
        plc_state = bool(self.plc_sender.control_byte & (1 << bit))
        button.blockSignals(True)
        button.setChecked(plc_state)
        button.blockSignals(False)

    def select_auto_mode(self) -> None:
        self._manual_transition_requested = False
        if not self.plc_sender.start_auto():
            self.label_5.setText("PLC STATUS: AUTO COMMAND FAILED")
            return
        self._set_mode(True)
        self._set_running_status(True)
        self._set_manual_buttons_enabled(False)
        self._sync_manual_buttons(1 << PLC_RUN_BIT)

    def select_manual_mode(self) -> None:
        # Give the PLC at least one STOP scan first. This lets Network 2 reset
        # outputs that were latched in AUTO before RUN+MAN is applied.
        if not self.plc_sender.stop_machine():
            self.label_5.setText("PLC STATUS: MAN COMMAND FAILED")
            return
        self._manual_transition_requested = True
        self._set_running_status(False)
        self._set_manual_buttons_enabled(False)
        self._sync_manual_buttons(0)
        QtCore.QTimer.singleShot(150, self._finish_manual_mode)

    def _finish_manual_mode(self) -> None:
        if not self._manual_transition_requested:
            return
        self._manual_transition_requested = False
        if not self.plc_sender.start_manual():
            self.label_5.setText("PLC STATUS: MAN COMMAND FAILED")
            return
        self._set_mode(False)
        self._set_running_status(True)
        self._set_manual_buttons_enabled(True)

    def _service_plc(self) -> None:
        self.plc_sender.service()
        if not CONFIG.plc_enabled:
            self.label_5.setText("PLC STATUS: DISABLED")
        elif not self.plc_sender.enabled:
            self.label_5.setText("PLC STATUS: SNAP7 MISSING")
        elif self.plc_sender.connected:
            control_byte = self.plc_sender.control_byte
            running = bool(control_byte & (1 << PLC_RUN_BIT))
            manual = bool(control_byte & (1 << PLC_MANUAL_BIT))
            self._set_running_status(running)
            self._set_mode(not manual)
            self._set_manual_buttons_enabled(running and manual)
            self._sync_manual_buttons(control_byte)
            self._set_binary_indicator(
                self.labelS1,
                bool(control_byte & (1 << PLC_SERVO1_BIT)),
            )
            self._set_binary_indicator(
                self.labelS2,
                bool(control_byte & (1 << PLC_SERVO2_BIT)),
            )
            self._set_binary_indicator(
                self.labelS3,
                bool(control_byte & (1 << PLC_SERVO3_BIT)),
            )
            self.label_5.setText(
                "PLC STATUS: CONNECTED | "
                f"TYPE: {self.plc_sender.type_word} | "
                f"QUEUE: {self.plc_sender.pending_count}"
            )
        else:
            error_text = self.plc_sender.last_error.strip()
            if error_text:
                self.label_5.setText(
                    f"PLC STATUS: DISCONNECTED | {error_text[:70]}"
                )
            else:
                self.label_5.setText("PLC STATUS: DISCONNECTED")
            self._set_running_status(False)
            self._set_manual_buttons_enabled(False)

    def _refresh_count_labels(self) -> None:
        self.labelDem1.setText(f"RIPE TOMATO: {self.counts[CLASS_RIPE]}")
        self.labelDem4.setText(
            f"RIPE SMALL TOMATO: {self.counts[CLASS_RIPE_SMALL]}"
        )
        self.labelDem2.setText(f"UNRIPE TOMATO: {self.counts[CLASS_UNRIPE]}")
        self.labelDem3.setText(f"BRUISED TOMATO: {self.counts[CLASS_BRUISED]}")

    def _begin_recording(self) -> None:
        raw_path, annotated_path = self.recorder.start()
        print(f"Raw video: {raw_path}")
        print(f"Annotated video: {annotated_path}")

    def start_processing(self) -> None:
        # START always commands RUN in AUTO mode, regardless of the previous
        # mode selected on the interface.
        self.select_auto_mode()
        if self.input_is_file:
            current_frame = self.capture.get(cv2.CAP_PROP_POS_FRAMES)
            total_frames = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if total_frames > 0 and current_frame >= total_frames - 1:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.tracker.reset()
        if not self.timer.isActive():
            self.timer.start(30)
        if not self.recorder.active:
            self._begin_recording()

    def stop_processing(self) -> None:
        self._manual_transition_requested = False
        self.plc_sender.stop_machine()
        self._set_manual_buttons_enabled(False)
        self._sync_manual_buttons(0)
        self.timer.stop()
        raw_path, annotated_path = self.recorder.stop()
        self._set_running_status(False)
        if raw_path is not None and annotated_path is not None:
            print(f"Recording saved: {raw_path}")
            print(f"Recording saved: {annotated_path}")

    def reset_statistics(self) -> None:
        self.tracker.reset()
        for class_name in self.counts:
            self.counts[class_name] = 0
        self.labelKT.setText("SIZE:")
        self.labelLoai.setText("TOMATO TYPE:")
        self._refresh_count_labels()

    def detect_tomatoes(self, frame: np.ndarray) -> list[YoloDetection]:
        prediction = self.model.predict(
            frame,
            conf=CONFIG.yolo_confidence,
            verbose=False,
        )[0]
        detections: list[YoloDetection] = []
        for box in prediction.boxes:
            class_id = int(box.cls.item())
            if class_id != CONFIG.yolo_tomato_class_id:
                continue
            x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
            detections.append(
                YoloDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(box.conf.item()),
                )
            )
        return detections

    def process_frame(self) -> None:
        success, frame = self.capture.read()
        if not success:
            self.stop_processing()
            if self.input_is_file:
                print(f"Finished input video: {self.input_path}")
            else:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Camera error",
                    "Cannot read camera frame.",
                )
            return

        raw_frame = frame.copy()
        detections = self.detect_tomatoes(raw_frame)
        tracks = self.tracker.update(detections, raw_frame)
        self.tracker.assign_display_ids(frame.shape[1])
        counting_line_x = int(frame.shape[1] * CONFIG.counting_line_ratio)
        cv2.line(
            frame,
            (counting_line_x, 0),
            (counting_line_x, frame.shape[0]),
            (0, 255, 255),
            3,
        )
        cv2.putText(
            frame,
            "PLC SEND LINE",
            (max(10, counting_line_x - 180), 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        visible_tracks: list[TomatoTrack] = []
        for track in tracks.values():
            if track.missed_frames > 0 or track.display_id is None:
                continue
            visible_tracks.append(track)
            class_name = track.classification()
            color = CLASS_COLORS[class_name]
            x1, y1, x2, y2 = track.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)

            label_lines = [
                f"#{track.display_id} {class_name.upper()}",
                (
                    f"Aavg={compact_number(track.average_area_px)}  "
                    f"Bmax={compact_number(track.maximum_bruise_area_px)}  "
                    f"Conf={track.confidence:.2f}"
                ),
            ]
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = CONFIG.overlay_font_scale
            font_thickness = CONFIG.overlay_font_thickness
            padding = CONFIG.overlay_text_padding
            line_gap = 7
            text_sizes = [
                cv2.getTextSize(line, font, font_scale, font_thickness)[0]
                for line in label_lines
            ]
            label_width = max(width for width, _ in text_sizes) + 2 * padding
            label_height = (
                sum(height for _, height in text_sizes)
                + line_gap * (len(label_lines) - 1)
                + 2 * padding
            )

            # Keep the label fully visible at the frame borders. Put it above
            # the fruit whenever possible and below it only near the top edge.
            label_x = max(0, min(x1, frame.shape[1] - label_width))
            if y1 >= label_height + 8:
                label_y = y1 - label_height - 6
            else:
                label_y = min(frame.shape[0] - label_height, y1 + 6)
            label_y = max(0, label_y)

            cv2.rectangle(
                frame,
                (label_x, label_y),
                (label_x + label_width, label_y + label_height),
                color,
                thickness=-1,
            )
            cursor_y = label_y + padding
            for line, (_, text_height) in zip(label_lines, text_sizes):
                cursor_y += text_height
                cv2.putText(
                    frame,
                    line,
                    (label_x + padding, cursor_y),
                    font,
                    font_scale,
                    (255, 255, 255),
                    font_thickness,
                    cv2.LINE_AA,
                )
                cursor_y += line_gap

            crossed_counting_line = (
                track.previous_centroid_x is not None
                and (
                    (
                        track.previous_centroid_x < counting_line_x
                        and track.centroid[0] >= counting_line_x
                    )
                    or (
                        track.previous_centroid_x > counting_line_x
                        and track.centroid[0] <= counting_line_x
                    )
                )
            )
            if crossed_counting_line and not track.counted:
                self.counts[class_name] += 1
                track.counted = True
                self._refresh_count_labels()
                self.on_tomato_counted(track.display_id, class_name)

        if visible_tracks:
            current_track = max(visible_tracks, key=lambda item: item.centroid[0])
            self.labelKT.setText(
                f"SIZE: {compact_number(current_track.average_area_px)}"
            )
            self.labelLoai.setText(
                f"TOMATO TYPE: {current_track.classification().upper()}"
            )

        if self.recorder.active:
            try:
                self.recorder.write(raw_frame, frame)
            except RuntimeError as error:
                self.stop_processing()
                QtWidgets.QMessageBox.critical(self, "Recording error", str(error))
                return

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_height, frame_width, channels = rgb_frame.shape
        image = QtGui.QImage(
            rgb_frame.data,
            frame_width,
            frame_height,
            channels * frame_width,
            QtGui.QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QtGui.QPixmap.fromImage(image).scaled(
            self.labelCam.size(),
            QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            QtCore.Qt.TransformationMode.SmoothTransformation,
        )
        self.labelCam.setPixmap(pixmap)

    def on_tomato_counted(self, track_id: int, class_name: str) -> None:
        print(f"Tomato #{track_id}: {class_name}")
        self.plc_sender.enqueue(track_id, class_name)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.timer.stop()
        self.plc_timer.stop()
        self.plc_sender.close()
        self.recorder.stop()
        self.capture.release()
        event.accept()


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    try:
        window = TomatoSortingWindow()
    except (FileNotFoundError, RuntimeError) as error:
        QtWidgets.QMessageBox.critical(None, "Startup error", str(error))
        return 1

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
