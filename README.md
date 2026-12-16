# Tomato Sorting Machine Using Computer Vision & PLC Control

An automated industrial vision and PLC-controlled sorting system that feeds, rotates, inspects, classifies, and sorts tomatoes by **ripeness color**, **calibrated size**, and **surface defects**, combining **YOLO26n + DeepSORT** multi-view tracking on PC with deterministic **Siemens S7-1200 PLC** actuator control over Ethernet (`python-snap7`).

## System Architecture

- **Vision & Tracking Pipeline (`YOLO26n` + `DeepSORT` + OpenCV)**:
  - Captures `1920 × 1080` @ 30 FPS via USB camera (`Logitech C920`) inside a light-shielded inspection chamber while a roller conveyor rotates each tomato (`≥ 2` revolutions across `600 mm` inspection zone).
  - Runs `YOLO26n` detection and `DeepSORT` (Kalman filter + MobileNet appearance embedding) to maintain a persistent track ID across multiple surface views.
  - Evaluates **HSV** ripeness ratios (red/yellow/green) with multi-frame state latching (`ripe_ever`, `unripe_ever`), **CIELAB** central-region chroma & brightness contrast for surface bruise/spot detection (`bruised_ever`), and rolling pixel-area thresholding (`small_area_px`).
  - Uses a virtual `PLC SEND LINE` (`counting_line_ratio = 0.83`) so each confirmed tomato transmits its final class code once in conveyor order.
- **Industrial Control & Hardware Isolation (`Siemens S7-1200` + `PC817`)**:
  - PC communicates directly with **Siemens S7-1200 CPU 1214C DC/DC/DC** (`192.168.0.1`) via `python-snap7` using read-modify-write handshake on `DB1` (`DBB0` control bits & `DBW2` tomato class code `1..4`).
  - **Custom 3-Channel PC817 Optocoupler PCB** isolates 24 VDC PLC high-speed PWM outputs (`Q0.0–Q0.2`, `4.7 kΩ` series LED resistors) from the isolated 6 VDC servo power rail (`Pololu D24V150F6`, `4.7 kΩ` pull-downs).
  - Four **E3F-DS10C4** diffuse photoelectric sensors (`I0.3–I0.6`) synchronize fruit arrival with **3× TowerPro MG996R** servo diverters and **Delta VFD-EL** AC motor drives.
- **Operator HMI (`PyQt6`)**:
  - Live annotated camera feed, real-time PLC status (`STOP`/`RUN`/`AUTO`/`MAN`/`S1..S3`), manual actuator jog controls in `MAN` mode, per-class counters, and synchronized raw + annotated MP4 session recording.

---

## Hardware & PLC I/O Mapping

### Core Components
| Subsystem | Component | Specification / Role |
|---|---|---|
| **PLC Controller** | Siemens S7-1200 CPU 1214C DC/DC/DC | `6ES7214-1AG40-0XB0`, 14 DI / 10 DO / 4 PWM / Ethernet |
| **Vision Sensor** | Logitech C920 Pro HD Webcam | `1920 × 1080` @ 30 FPS, `78°` dFOV, mounted at `0.53 m` |
| **Feeding Drive** | Oriental Motor SCM315GV-EC + 3GV180B | 15 W single-phase + `US2D15-EC-CC` controller (`4.77 rpm`) |
| **Roller Inspection Drive** | Oriental Motor 4IK25GN-SH + 4GN60K | 25 W 3-phase + `Delta VFD002EL21A` (`47.24 Hz`) |
| **Sorting Drive** | GPG 6IK250GU-S2 + 6GU12.5K | 250 W 3-phase + `Delta VFD004EL21A` (`45.57 Hz`) |
| **Sensors** | 4× E3F-DS10C4 | 24 VDC PNP diffuse photoelectric sensors |
| **Sorting Actuators** | 3× TowerPro MG996R | 6 VDC PWM servo diverter arms (`0°→45°→0°` within `0.85 s`) |
| **PWM Isolation** | Custom 3-Channel PC817 PCB | Galvanic isolation between `N24` (24 VDC) and `N6` (6 VDC) |
| **Power Supplies** | Mean Well LRS-350-24 + Pololu D24V150F6 | 24 VDC main bus (`14.6 A`) + isolated 6 VDC servo rail (`15 A`) |

### PLC I/O & DB1 Memory Map (`PLCTomatoSender`)
| Address | Signal / Symbol | Function |
|---|---|---|
| `I0.0` – `I0.2` | `Start`, `Stop`, `E-stop` | System start, normal stop, and safety feedback |
| `I0.3` – `I0.6` | `Signal 1..4` (`E3F-DS10C4`) | Feeding, inspection, sorting trigger, and exit sensors |
| `Q0.0` – `Q0.2` | `PWM 1..3` | Isolated servo diverter PWM via PC817 |
| `Q0.3` – `Q0.5` | `K1`, `MI1-1`, `MI1-2` | Feeding relay and Roller/Sorting VFD run signals |
| `DB1.DBB0` | `run`, `man`, `xt`, `bt`, `sv1..sv3` | Auto/Manual mode & manual actuator test bits (`DBX0.0–0.6`) |
| `DB1.DBW2` | `loai` (`Int`) | Tomato class (`1`: Ripe small, `2`: Ripe, `3`: Unripe, `4`: Bruised) |

---

## Project Structure

```text
tomato-sorting-machine/
├── src/
│   └── tomato_sorter.py                            # Main PyQt6 + YOLO26n + DeepSORT + Snap7 PLC app
├── docs/
│   ├── Technical_Report_Tomato_Sorting_Machine.pdf # Mechanical, electrical, vision & verification report
│   ├── Drawing_Electrical_Schematic.pdf            # S7-1200 PLC, VFD, PC817 isolation & power schematic
│   ├── Drawing_Mechanical_Assembly.pdf             # 3-conveyor assembly drawing & BOM
│   ├── Drawing_Conceptual_Design.pdf               # System trade-off & architecture selection
│   └── Drawing_Algorithm_Flowchart.pdf             # Main, conveyor, servo & sorting flowcharts
├── media/                                          # Photos and experimental demo videos
├── requirements.txt                                # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## Documentation & Engineering Drawings

- [Technical Report (PDF)](docs/Technical_Report_Tomato_Sorting_Machine.pdf) — Mechanical conveyor calculations (`200 kg/h`), electrical & PC817 isolation design, YOLO26n + DeepSORT multi-view algorithm, and prototype verification.
- [Electrical Schematic (PDF)](docs/Drawing_Electrical_Schematic.pdf) — Power distribution, Siemens S7-1200 CPU 1214C I/O wiring, PC817 isolation circuit, VFDs, and servos.
- [Mechanical Assembly Drawing (PDF)](docs/Drawing_Mechanical_Assembly.pdf) — Full assembly views and Bill of Materials.
- [Conceptual Design Drawing (PDF)](docs/Drawing_Conceptual_Design.pdf) — Feeding/inspection, sorting, drive, control, and detection model comparison.
- [Algorithm Flowchart (PDF)](docs/Drawing_Algorithm_Flowchart.pdf) — System control and multi-view tomato classification flowcharts.

---

## Installation & Usage

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure Snap7 shared library and trained YOLO weights `best.pt` are available in the working directory, and update `VisionConfig.input_source` / `recording_directory` in `src/tomato_sorter.py` as needed.)*

2. **Run the application**:
   ```bash
   python src/tomato_sorter.py
   ```

---

## Verification Summary

- **4-Class Vision Evaluation** (200 balanced test samples): **98.5%** classification accuracy across Ripe (`96%`), Ripe Small (`98%`), Unripe (`100%`), and Bruised (`100%`).
- **DeepSORT Multi-View Tracking**: **198 / 200** stable track IDs with one-fruit-at-a-time PLC transmission (`DB1.DBW2`).
- **End-to-End Integrated Sorting**: **96%** final-bin sorting accuracy across all 4 output classes.

---

## Author

- **Đào Công Tài**
