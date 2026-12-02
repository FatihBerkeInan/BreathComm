<div align="center">

# BreathComm
### A wearable interface for breathing-based communication

Personalized decoding of three-breath patterns into eight everyday words.

[How it works](#how-it-works) · [Results](#results) · [Data & models](docs/data-and-models.md) · [Try the simulator](#try-it-without-hardware) · [Methods](docs/methods.md) · [Code guide](docs/code-guide.md)

</div>

---

## Project overview

BreathComm investigates controlled breathing as an accessible communication channel. Three-breath patterns encode words such as **“help,” “water,” and “pain,”** with depth, duration, and timing providing the structure for personalized decoding.

The system integrates respiratory-belt and surface EMG acquisition, calibrated word templates, signal classification, spirometer waveform reconstruction, and interactive training interfaces. Reported performance reflects retrospective evaluation within recordings; prospective validation is a subsequent development stage.

## How it works

<table>
<tr><td width="50%" valign="top">

**Three breaths form a word**

Depth, duration, and the spacing between breaths define the pattern. Each recording has its own calibrated word-template mapping.

<img src="docs/figures/breathing-code.svg" alt="Illustrative three-breath code showing breath depth, duration, and gaps" width="440">

</td><td width="50%" valign="top">

**Wearable inputs, a separate reference**

The belt measures chest expansion; EMG captures muscle activity. The spirometer is a reference for reconstruction, not a wearable classifier input.

<img src="docs/figures/hardware-system.svg" alt="Respiratory belt and EMG acquisition through Arduino UNO R4, with a separate spirometer reference" width="440">

</td></tr>
</table>

The included buffered firmware targets an **Arduino UNO R4 Minima**, requests **14-bit ADC readings**, and samples each of three channels at approximately **1,200 samples/s**. See [hardware and acquisition](docs/hardware.md) for channel order and timing details.

## Results

### Correlation-fusion word decoding

| Input | Decoder | Correct / total | Word accuracy |
| :--- | :--- | ---: | ---: |
| Respiratory belt | Belt template correlation | 342 / 408 | 83.8% |
| Belt + EMG | Weighted correlation fusion | 350 / 408 | **85.8%** |
| EMG | Learned EMG template correlation | 95 / 408 | 23.3% |
| Belt + EMG | Previous adaptive hybrid | 317 / 408 | 77.7% |

<p align="center"><img src="results/correlation_fusion_v1/figures/accuracy.svg" alt="Held-out word accuracy for the new correlation-fusion decoder and comparison methods across 17 recording IDs" width="780"></p>

*Bars show the mean accuracy across 17 recording IDs, whiskers show sample SD, and the dashed line marks 12.5% chance.*

Fusion scored 2.0 percentage points above belt alone and 8.1 points above the previous hybrid. Neither difference reached statistical significance after Holm correction.

[Statistical tests and confusion matrices](docs/correlation-fusion.md) · [Decoder code](research/correlation_fusion_v1/) · [Original results and paired chart](docs/results.md#word-classification)

### Spirometer waveform reconstruction

At **500 ms added acquisition delay**, belt-based reconstruction had mean **Pearson r = 0.530** and **R² = 0.263** across recording IDs. The target is recorded inspiration-only spirometer ADC, rather than calibrated airflow or lung volume.

<p align="center"><img src="docs/figures/reconstruction.svg" alt="Reconstruction correlation and R squared for belt, combined, and EMG inputs at 500 ms added delay" width="780"></p>

**Evaluation design:** three complete rounds were evaluated by holding out one round at a time within each recording. The reporting cohort has 17 numbered recording IDs, each contributing 24 word trials. Recording IDs can include repeat recordings from the same person. One near-floor belt recording was excluded after results were reviewed. Including all 18 IDs gives **80.1%** belt word accuracy.

[Detailed results and confusion matrices](docs/results.md) · [Evaluation choices and limitations](docs/methods.md) · [Aggregate result tables](results/)

## Download the study data and models

The [research release](https://github.com/FatihBerkeInan/breathcomm_app/releases/tag/data-v1) includes **18 numbered recordings**, **378 fold-trained model files**, saved predictions, and checksums. The 17-recording reporting cohort and S13 sensitivity recording are both available, with identifying metadata removed.

[Download recordings](https://github.com/FatihBerkeInan/breathcomm_app/releases/download/data-v1/BreathComm-recordings-v1.zip) · [Download models](https://github.com/FatihBerkeInan/breathcomm_app/releases/download/data-v1/BreathComm-models-v1.zip) · [Replay or retrain](docs/data-and-models.md)

## Try it without hardware

Use Python 3.11 or newer:

```bash
git clone https://github.com/FatihBerkeInan/breathcomm_app.git
cd breathcomm_app
python -m venv .venv
```

Activate the environment, then install the application dependencies:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m breathcomm --source sim --participant DEMO --windowed
```

This opens the simulated acquisition and template-training interface. Simulated sensor traces are generated by software; this mode does not demonstrate the reported classifier accuracy.

A separate breathing-pattern game includes a **Demo (simulated)** mode:

```bash
python poster_game/app.py
```

Choose **Demo (simulated)** in the application. Its score is a pattern-following game score, not word-classification accuracy.

## Explore the code

| Component | What is included |
| :--- | :--- |
| [Acquisition and training interface](breathcomm/) | Sensor streams, calibration, word templates, session handling, and desktop UI |
| [Three-round recording protocol](word_rounds/) | Calibrated templates and randomized eight-word rounds |
| [Buffered Arduino firmware](arduino/word_rounds_r4_buffered/) | Timer-driven acquisition and explicit overflow/error reporting |
| [Personalized research pipelines](research/) | Word classification, training-round policy selection, regression, and held-out-round evaluation |
| [Breathing-pattern game](poster_game/) | Interactive feedback, synthetic demo, and generated-signal checks |
| [Figures and aggregate results](docs/figures/) | Selected final figures, with [summary CSVs](results/) |

The research source retains the numerical pipeline used for the final evaluation, with portable local-manifest/output handling. The study recordings and saved evaluation models are available in the [research release](https://github.com/FatihBerkeInan/breathcomm_app/releases/tag/data-v1). Use the [download and replay guide](docs/data-and-models.md) to test the models or train new ones; the simulator and game can also run without study data.

## Development priorities

Further development focuses on fresh-session evaluation, testing with intended users, calibration consistency, and automatic word-end detection. These priorities connect decoding performance with the reliability and usability of the complete communication workflow.

[Reproduction and source notes](docs/reproducibility.md)

## Team

Fatih B. Inan · Al Ahmadi · Zain Ali · Hayden Lewis · Shannen Wang

[Research profile](https://scholar.google.com/citations?user=NAZg13cAAAAJ) · [finan3@gatech.edu](mailto:finan3@gatech.edu)
