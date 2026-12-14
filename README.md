# 3D Rotation Fit & Tolerance Analysis Tool

A Python desktop application for exploring **clearance between two rotating components** under geometric tolerances, shaft-hole fits, and optional gravity-driven play. It combines a 3D geometric sweep search, Monte Carlo tolerance simulation, distribution plots, and an interactive rotation animation.

> **Status:** Engineering analysis prototype. The statistical assumptions and geometric simplifications must be reviewed before using results for design release or production capability decisions.

## Features

- **3D rotating geometry:** Define two rotation axes and two mating-edge line segments using XYZ coordinates (mm).
- **Rotation sweep:** Configure angular ranges, clockwise/counterclockwise direction, and axis reversal for each component.
- **Nominal minimum-distance search:** Coarse 40 x 40 angular grid followed by a local 20 x 20 refinement; evaluates shortest distance between the two line segments.
- **Tolerance inputs:** Shaft and hole sizes, bilateral deviations, positional tolerance, and profile tolerance.
- **Monte Carlo simulation:** Sample dimensional and geometric variations; default simulation count is 1,000,000.
- **Optional gravity model:** Select a global gravity direction and choose shaft-moving or hole-moving assumptions for each joint.
- **Axial play diagnostics:** Evaluate axial stop/space clearance, interference frequency, and a simplified axial position distribution.
- **Results:** Mean and standard deviation of simulated gap, 3-sigma interval, fractions outside gap limits, a calculated Cpk-like index, and variance-based contribution bars.
- **Visualization:** Gap histogram with a normal curve and tolerance limits, contribution chart, and a 3D animation with rotation paths, gap history, view presets, pause, speed, and frame controls.

## Requirements

- Python 3.10+ recommended
- NumPy and Matplotlib (see [`requirements.txt`](requirements.txt))
- Tkinter, usually supplied with Python on Windows/macOS; some Linux distributions require a separate OS package such as `python3-tk`
- A graphical desktop session (the app is not headless)

## Installation

```bash
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

Keep the supplied script in the same directory as this README and run:

```bash
python "tolerance_tool 20260303.py"
```

A splash screen appears before the main application opens.

### Workflow

1. **Base Axis A / B:** Enter two XYZ points for each rotation axis and specify shaft/hole diameters and tolerances.
2. **Rotating Part A / B:** Enter the two endpoints of each mating edge, rotation angle, direction, and profile tolerance.
3. **Axial inputs:** Optionally enter axial stop and space dimensions and tolerances.
4. **Criteria:** Set the acceptable minimum and maximum gap (mm).
5. **Gravity (optional):** Enable the model, choose the gravity vector and which joint(s) it affects.
6. **Single-point diagnosis:** Evaluate the nominal edge-to-edge distance at specific angles.
7. **Run Analysis:** Search for the nominal minimum gap and run the Monte Carlo simulation.
8. **3D Animation:** Inspect the rotating line segments, swept surfaces, and gap history.

## Underlying calculation

### Rotation

Each mating edge rotates about its specified axis using Rodrigues' rotation formula. The program computes the minimum Euclidean distance between the two finite line segments at each sampled angular pair.

### Statistical tolerance model

For a dimensional input with nominal value `nom` and upper/lower deviations `up`, `low`, the code samples:

```text
mean = nom + (up + low) / 2
sigma = (up - low) / 6
sample ~ Normal(mean, sigma)
```

Position and profile contributions are modeled as independent zero-mean normal random variables. Clearance fits contribute a randomly projected radial play term, unless replaced by the selected gravity-bias approximation.

The simulated gap is assembled as the nominal minimum edge-to-edge distance plus scalar tolerance contributions. The model is **not** a full rigid-body assembly variation solver.

### Statistics

- Mean, standard deviation, and mean +/- 3 standard deviations
- Sample fractions below the lower specification limit (LSL) and above the upper specification limit (USL)
- `min((mean-LSL)/(3*sigma), (USL-mean)/(3*sigma))` when `sigma > 0`
- Variance-based component contribution percentages

**Important:** The reported `CPK` is computed from an assumed Monte Carlo distribution, not measured production-process data. It must not be presented as a verified manufacturing Cpk.

## Limitations and validation notes

- **Geometry is simplified:** Mating features are represented by line segments, not full solid surfaces. The computed separation does not independently verify interference of full 3D parts.
- **Worst-case wording:** The angular search identifies an approximate *minimum nominal geometric distance*. The Monte Carlo simulation estimates a distribution; it does not perform an exhaustive worst-case tolerance-stack search.
- **Distribution assumptions:** Normal distributions, independent tolerance terms, and the 6-sigma interpretation of dimensional limits are modeling assumptions, not guaranteed manufacturing behavior. Normal samples are not truncated at drawing limits.
- **Gravity approximation:** The model projects maximum radial clearance along gravity and the local gap direction; it is not a force/contact equilibrium or dynamic simulation.
- **Axial play:** Axial clearance/interference and axial position are reported separately. In the supplied code, the axial-position sample is **not applied to the main simulated gap calculation**.
- **Contribution chart:** The displayed variance ratios are heuristic, particularly when gravity replaces random float terms or components are correlated; the terms should not automatically be interpreted as a rigorous sensitivity decomposition.
- **Numerical safeguards:** Zero-length axes, zero-variance distributions, invalid tolerance ranges, and nonpositive sample counts are not comprehensively validated. Check inputs before running.
- **Performance:** The default 1,000,000 Monte Carlo samples may take significant memory/time. Start with a smaller count to confirm your configuration.

Validate predictions against representative CAD clearance checks, physical measurements, and measured manufacturing distributions before relying on them for product decisions.

## Repository structure

```text
.
├── README.md
├── requirements.txt
└── tolerance_tool 20260303.py
```

## Suggested future improvements

- Add robust input validation and reproducible random seeds.
- Separate geometry, statistical calculations, and GUI into testable modules.
- Add unit tests for segment distance, rotation matrices, and tolerance calculations.
- Incorporate axial displacement into the 3D clearance geometry if required by the assembly.
- Provide an example using synthetic, non-proprietary coordinates and optional CSV export.

## Confidentiality and license

The original script contains example coordinates and assembly-specific settings. Confirm that these values, the code, and any screenshots are approved for public release before uploading to GitHub.

No open-source license has been selected. Add a `LICENSE` file only after confirming ownership and intended reuse permissions.

## Author

Song Ge
