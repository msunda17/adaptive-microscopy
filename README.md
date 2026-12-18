# adaptive-microscopy
Physics-Based Adaptive Microscopy

### FusionScope Hackathon — Find It, Measure It

An intelligent microscopy workflow that combines physics-based image reconstruction, computer vision, multimodal microscopy, and literature-grounded AI agents to explain image contrast and recommend the next most informative scientific measurement.

---

## 1. Problem Statement

Scanning Electron Microscopy (SEM) provides detailed surface images. However, interpreting the origin of image contrast remains challenging because similar features can arise from different physical properties.

A bright or dark region in an SEM image may originate from:

- Surface topography
- Compositional variations
- Crystallographic orientation
- Surface charging
- Differences in material properties
- Imaging artifacts

Conventionally, microscopists manually identify regions of interest (ROIs), select complementary characterization techniques, and interpret the resulting measurements.

This process requires significant expertise, instrument time, and experimental resources.

Our solution automates feature discovery, contrast interpretation, measurement prioritization, and experimental decision support using an AI-orchestrated microscopy workflow.

---

## 2. Objectives

- Explain the origin of contrast observed in Secondary Electron (SE) images.
- Separate topographical and composition-sensitive signals using four-quadrant BSD images.
- Reconstruct relative three-dimensional surface morphology.
- Automatically identify scientifically significant regions of interest.
- Retrieve relevant scientific literature through Valency MCP.
- Generate evidence-based measurement recommendations using Gemini.
- Validate predictions using AFM, EDS, and FIRE measurements where available.
- Estimate acquisition time and recommend higher-resolution measurements when necessary.
- Minimize redundant measurements and unnecessary instrument usage.

---

## 3. System Architecture

```mermaid
flowchart TD
    A[SEM Survey Images] --> B[Image Preprocessing]
    B --> C[Four-Quadrant BSD Decomposition]

    C --> D[Relative Height Reconstruction]
    C --> E[Composition-Sensitive Contrast]
    C --> F[Surface Slope Mapping]

    D --> G[Feature Detection]
    E --> G
    F --> G

    G --> H[ROI Selection and Clustering]
    H --> I[Multimodal Evidence Assembly]

    I --> J[Gemini AI Orchestrator]
    K[Valency MCP] --> L[Scientific Literature Retrieval]
    L --> J

    J --> M[Measurement Ranking]

    M --> N[AFM]
    M --> O[EDS]
    M --> P[FIRE]
    M --> Q[Repeat SEM]

    N --> R[Measurement Quality Assessment]
    O --> R
    P --> R
    Q --> R

    R --> S{Sufficient Evidence?}

    S -->|Yes| T[Scientific Interpretation]
    S -->|No| U[Recommend Targeted Reacquisition]

    U --> J
```

The architecture follows a sequential measurement strategy. It can begin with SEM survey data and request complementary measurements as scientific uncertainties emerge.

The current implementation supports archived-data analysis and measurement recommendations. Direct autonomous instrument control remains a future extension.

---

## 4. Supported Imaging Modalities

| Modality | Measurement | Scientific Purpose |
|---|---|---|
| SE | Secondary electron intensity | Surface morphology and fine features |
| BSD | Backscattered electron intensity | Material-sensitive and directional contrast |
| AFM | Surface height | Quantitative topographical validation |
| EDS | Elemental X-ray spectra | Elemental composition analysis |
| FIRE | Mechanical response | Local stiffness and mechanical heterogeneity |

---

## 5. Dataset

The workflow evaluates three microscopy survey fields.

| Dataset | Image Resolution | Selected Areas | Spot Groups | Detected Spots |
|---|---:|---:|---:|---:|
| Brass | 1000 × 1000 | 4 | 2 | 165 |
| Polymer | 1000 × 1000 | 4 | 3 | 226 |
| Polymer — Broad Area | 1000 × 1000 | 6 | 3 | 44 |
| **Total** | | **14** | **8** | **435** |

The workflow identified **22 measurement candidates**, consisting of 14 individual regions and eight representative spot groups.

Spot counts represent detections across survey fields and may include overlapping physical features.

### Input Data

The primary survey requires an SE image and four directional BSD images.

```text
Dataset/
├── SE/
│   └── se.tif
├── BSD/
│   ├── bsd_NE.tif
│   ├── bsd_NW.tif
│   ├── bsd_SE.tif
│   └── bsd_SW.tif
├── AFM/
├── EDS/
└── FIRE/
```

The directory structure above illustrates the logical organization of the input data. Actual archive paths depend on the supplied dataset.

AFM, EDS, and FIRE data are used for subsequent validation when available.

---

## 6. Methodology

### Stage 1 — Image Preprocessing

The workflow loads the microscopy images, verifies their compatibility, and prepares numerical arrays for quantitative analysis.

Processing includes:

- TIFF image loading
- Missing-pixel identification
- Intensity normalization
- Gaussian filtering
- Multiscale feature extraction
- Spatial coordinate handling

### Stage 2 — Four-Quadrant BSD Signal Decomposition

A four-quadrant backscattered electron detector captures directional differences in electron intensity.

These differences provide information about surface orientation, while the summed detector signal provides composition-sensitive information.

#### Total BSD Intensity

$$
S = I_{NE} + I_{NW} + I_{SE} + I_{SW}
$$

#### Normalized Directional Signals

$$
d_1 = \frac{I_{NE}-I_{NW}}{S}
$$

$$
d_2 = \frac{I_{SW}-I_{SE}}{S}
$$

#### Surface Gradient Estimation

Using the selected detector orientation convention:

$$
g_x = \frac{d_1+d_2}{\sqrt{2}}
$$

$$
g_y = \frac{d_2-d_1}{\sqrt{2}}
$$

#### Surface Slope Magnitude

$$
G = \sqrt{g_x^2+g_y^2}
$$

The resulting maps provide complementary evidence for interpreting SEM contrast.

| Signal | Interpretation |
|---|---|
| High slope | Potential surface relief |
| High BSD brightness variation | Potential material or orientation difference |
| High slope and brightness variation | Mixed contrast |
| Weak signals | Unresolved feature or possible imaging artifact |

BSD brightness alone cannot establish elemental composition. EDS measurements are required to investigate elemental differences.

---

### Stage 3 — Three-Dimensional Surface Reconstruction

The estimated directional gradients are integrated to reconstruct relative surface height.

The reconstruction follows a regularized gradient integration approach inspired by published four-quadrant BSD reconstruction methods [1].

A representative optimization formulation is:

$$
\hat{h} =
\arg\min_h
\left[
\|\nabla h-\mathbf{g}\|_2^2
+
\lambda\|h\|_2^2
\right]
$$

Where:

- $h$ is the reconstructed surface height.
- $\mathbf{g}$ represents the estimated surface gradients.
- $\lambda$ is the regularization parameter.

The notebook uses a Discrete Cosine Transform (DCT) based integration approach with a default regularization parameter of:

$$
\lambda = 0.0001
$$

#### Generated Visualizations

- Relative height map
- Surface slope map
- Total BSD intensity map
- Interactive 3D surface reconstruction
- Composition-sensitive surface coloring
- Local height profiles
- Magnified feature visualizations

The reconstructed height remains relative until validated and calibrated against an independent height measurement such as AFM.

---

### Stage 4 — Feature Detection and ROI Selection

The feature detection pipeline identifies distinctive regions using both SE and BSD information.

#### Algorithms Used

| Algorithm | Purpose |
|---|---|
| Difference of Gaussians | Multiscale feature enhancement |
| Gaussian Filtering | Noise suppression |
| Median Absolute Deviation | Robust anomaly detection |
| Connected Component Analysis | Individual feature identification |
| Morphological Operations | Feature refinement |
| Percentile Analysis | Relative feature significance |
| K-Means Clustering | Grouping similar features |
| Silhouette Score | Cluster selection |
| Spatial Overlap Filtering | Duplicate ROI reduction |

Each selected region is characterized using:

- SE detail percentile
- BSD detail percentile
- Surface slope percentile
- Material contrast percentile
- Brightness direction
- Spatial coordinates
- Region dimensions
- Feature classification

The workflow uses unsupervised and physics-based methods, avoiding the need for a large manually labeled training dataset.

---

### Stage 5 — Contrast Classification

Features are classified according to the available microscopy evidence.

| Classification | Physical Hypothesis | Recommended Measurement |
|---|---|---|
| Shape | Surface topography | AFM |
| Shape + BSD brightness | Mixed topographical and material contrast | AFM followed by EDS if necessary |
| BSD brightness with weak slope | Potential material variation | EDS or mechanical characterization |
| Dark BSD with little slope | Potential material heterogeneity | Targeted EDS |
| Bright BSD with steep sides | Combined geometry and brightness effects | AFM followed by EDS if unresolved |
| Weak evidence | Uncertain feature | Repeat SEM or defer |

These classifications represent testable hypotheses.

---

## 7. AI Agent Orchestration

### Google Gemini

The workflow integrates Gemini as a scientific decision-support agent.

**Model used:** `gemini-3.5-flash-lite`

The agent is designed to evaluate:

- Detected features
- Numerical evidence
- ROI image panels
- Surface reconstruction results
- Available measurement modalities
- Previous experimental measurements
- Scientific literature
- Measurement quality
- Experimental objectives

The agent generates a prioritized measurement plan for the microscopist.

### Valency MCP Integration

Valency MCP provides access to scientific literature through a remote Model Context Protocol server.

**Endpoint**

```text
https://mcp.valency.io/
```

The integration supports:

- Scientific paper discovery
- Semantic literature search
- Abstract retrieval
- Source verification
- Literature-based measurement recommendations
- DOI-linked references

### Literature Retrieval Funnel

```mermaid
flowchart TD
    A[Detected Microscopy Features] --> B[Material-Specific Search]
    B --> C[Valency MCP Literature Retrieval]
    C --> D[Abstract Extraction]
    D --> E[Scientific Relevance Filtering]
    E --> F[Feature and Literature Matching]
    F --> G[Identify Additional Hypotheses]
    G --> H[Compare with Experimental Evidence]
    H --> I[Gemini Measurement Ranking]
    I --> J[Recommendations with Citations]
```

The literature review is designed to identify relevant scientific mechanisms and additional features worth investigating.

It also establishes the limitations of transferring findings from published studies to the current specimen.

### Multimodal Agent Input

The revised agent implementation assembles image panels containing:

- Original SE image
- Highlighted ROI
- Cropped SE image
- BSD intensity map
- Surface slope map
- Relative height map, when available

Each panel is associated with a unique ROI identifier to maintain consistency between the experimental evidence and the generated recommendation.

---

## 8. Multimodal Measurement Validation

### Atomic Force Microscopy — AFM

AFM provides independent surface-height measurements for validating BSD-based reconstruction.

The processing workflow includes:

1. ROI coordinate conversion
2. Spatial registration and overlap assessment
3. Selected-region extraction
4. Plane correction
5. Surface roughness calculation
6. Trace–retrace comparison
7. Measurement quality assessment
8. Higher-resolution acquisition planning

#### RMS Surface Roughness

$$
S_q =
\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}(z_i-\bar{z})^2
}
$$

#### Estimated AFM Acquisition Time

$$
T_{AFM} =
\frac{N_{lines}}{f_{line}}
$$

Where the line frequency represents completed scan lines per second.

---

### Energy-Dispersive X-ray Spectroscopy — EDS

EDS investigates whether BSD brightness variations correspond to measurable elemental differences.

The processing workflow includes:

1. Spectral cube loading
2. ROI extraction
3. Element-specific peak selection
4. Background subtraction
5. Elemental intensity mapping
6. Signal-to-noise ratio estimation
7. Acquisition-time optimization

#### Estimated EDS Acquisition Time

$$
T_{EDS} = N_x N_y t_{dwell}
$$

Under counting-limited conditions, the required dwell time can be estimated using:

$$
t_{new} =
t_{current}
\left(
\frac{SNR_{target}}{SNR_{current}}
\right)^2
$$

The estimate assumes comparable acquisition conditions and must be validated experimentally.

---

### FIRE Mechanical Characterization

FIRE provides an additional measurement pathway for investigating mechanical heterogeneity, particularly in polymer samples.

Potential applications include:

- Mechanical domain identification
- Local stiffness comparison
- Polymer phase differentiation
- Correlation between morphology and mechanical properties

The optional FIRE validation was skipped in the recorded experimental run.

---

## 9. Experimental Results

### 9.1 Feature Classification

| Feature Category | Detected Areas | Percentage |
|---|---:|---:|
| Shape-dominated | 8 | 57.14% |
| Shape + BSD brightness | 5 | 35.71% |
| BSD brightness with weak slope | 1 | 7.14% |
| **Total** | **14** | **100%** |

Surface topography was the dominant candidate explanation for the majority of selected regions.

### 9.2 Significant Regions of Interest

| ROI | Sample | SE Detail | BSD Detail | Slope | Material | Classification |
|---|---|---:|---:|---:|---:|---|
| R01 | Brass Area 1 | 100.00 | 100.00 | 98.44 | 95.31 | Mixed |
| R03 | Brass Area 3 | 90.39 | 93.26 | 92.29 | 37.83 | Shape |
| R07 | Polymer Area 1 | 99.69 | 98.46 | 99.69 | 59.57 | Shape |
| R09 | Polymer Area 3 | 78.00 | 100.00 | 76.75 | 99.25 | Mixed |
| R10 | Polymer Area 4 | 42.38 | 57.34 | 46.26 | 92.24 | Material candidate |
| R14 | Polymer Broad Area 1 | 99.35 | 99.96 | 98.38 | 98.62 | Mixed |
| R15 | Polymer Broad Area 2 | 98.93 | 100.00 | 92.13 | 99.82 | Mixed |
| R18 | Polymer Broad Area 5 | 88.55 | 58.68 | 83.72 | 93.02 | Mixed |

All numerical scores represent within-field percentiles.

### 9.3 Brass Surface Reconstruction

| Metric | Result |
|---|---:|
| Survey image resolution | 1000 × 1000 |
| Missing pixels per BSD quadrant | 2,246 |
| Nominal gradient consistency | 34.38% |
| Selected orientation consistency | 97.03% |
| BSD–AFM height Spearman correlation | −0.142 |

The selected detector orientation improved internal gradient consistency.

The weak correlation with AFM indicates that spatial registration, height calibration, and reconstruction accuracy require further investigation.

Internal consistency alone does not establish quantitative reconstruction accuracy.

### 9.4 Brass Area 1 — AFM Results

| Parameter | Result |
|---|---:|
| Selected ROI dimensions | 9.746 × 9.746 µm |
| Native AFM crop | 203 × 151 pixels |
| ROI coverage | 74.58% |
| RMS surface height | 80.75 nm |
| Trace–retrace disagreement proxy | 6.69 nm |
| Configured quality target | 1.00 nm |

#### Interpretation

The selected region exhibits substantial surface-height variation.

Incomplete spatial coverage and trace–retrace disagreement justify additional registration and tracking checks before quantitative comparison with the reconstructed BSD surface.

### 9.5 Brass Area 1 — EDS Results

| Parameter | Result |
|---|---:|
| Original spectral cube | 90 × 90 × 2048 |
| Selected EDS crop | 22 × 22 |
| Approximate pixel spacing | 444 nm |
| Original dwell time | 500 ms |
| Copper Kα median SNR | 19.74 |
| Zinc Kα median SNR | 12.57 |
| Pixels below SNR 5 | 0% |

Both copper and zinc exhibited sufficient counting precision for further spectral comparison.

The available measurements do not independently establish chemical segregation or the presence of secondary phases.

---

## 10. Literature Retrieval and Agent Performance

The recorded Gemini and Valency execution produced the following results.

| Metric | Result |
|---|---:|
| Total measurement candidates | 22 |
| Brass abstracts parsed | 18 |
| Polymer abstracts parsed | 25 |
| Total abstract records | 43 |
| Verified literature matches retained | 1 |
| Ranked measurement candidates | 22 |
| Recorded execution time | 29.2 seconds |

The retained polymer study investigated frequency-dependent mechanical responses in polymer domains [2].

This finding supports controlling measurement frequency during mechanical characterization.

### Validation Status

The recorded Gemini execution received numerical evidence without image panels and recommended AFM as the first measurement for all 22 candidates.

The revised implementation corrects ROI coordinate extraction and associates microscopy images with the corresponding recommendation rows.

The corrected image mapping has been tested using synthetic inputs. An experimental multimodal rerun remains necessary to evaluate its effect on ranking accuracy.

---

## 11. Recommended Measurement Priorities

The following priorities combine experimental evidence, measurement quality, and scientific information value.

| Priority | Target | Recommended Action | Scientific Objective |
|---:|---|---|---|
| 1 | Brass R01 | AFM registration and targeted rescan | Validate surface relief |
| 2 | Brass R01 and R03 | Matched-slope EDS comparison | Investigate residual chemical contrast |
| 3 | Polymer R10 and R09 | AFM followed by targeted EDS if justified | Separate material and geometric contrast |
| 4 | Polymer R07 and R08 | AFM and FIRE | Investigate mechanical heterogeneity |
| 5 | Polymer R14, R15 and R18 | Comparative surface profiling | Explain bright and dark mixed features |

These priorities represent an evidence-based experimental plan developed from the recorded results.

---

## 12. Acquisition-Time Optimization

The workflow estimates the instrument time required for targeted higher-resolution measurements.

### Proposed Brass Area 1 Acquisition

| Parameter | AFM | EDS |
|---|---:|---:|
| Proposed resolution | 256 × 256 | 44 × 44 |
| Approximate pixel spacing | 38 nm | 221 nm |
| Acquisition setting | 0.5 lines/s | 79 ms/pixel |
| Estimated acquisition time | 512 s | 153 s |
| Estimated duration | 8 min 32 s | 2 min 33 s |

**Estimated combined acquisition time: 11 minutes 5 seconds**

These estimates exclude instrument initialization, positioning, stabilization, drift correction, and other operational overheads.

A finer sampling interval does not necessarily improve physical resolution beyond the instrument's capabilities.

---

## 13. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab |
| Numerical Computing | NumPy |
| Scientific Computing | SciPy |
| Image Processing | Scikit-image |
| Image Loading | Tifffile |
| Data Visualization | Matplotlib |
| Interactive 3D Visualization | Plotly |
| Machine Learning | K-Means Clustering |
| AI Orchestration | Google Gemini |
| Literature Retrieval | Valency MCP |
| MCP Communication | Streamable HTTP |
| API Communication | HTTPX |
| Data Exchange | JSON, CSV, HTML |

---

## 14. Installation and Setup

### Step 1 — Open the Notebook

[Open in Google Colab](https://colab.research.google.com/drive/1ig88QedY40KIfyk-98wA0R2isNDu962t?usp=sharing)

### Step 2 — Install Dependencies

```python
%pip install -q numpy scipy matplotlib plotly \
    scikit-image tifffile pandas pillow \
    "mcp>=1.29,<2" \
    "google-genai>=1,<3" \
    "httpx>=0.28,<1"
```

### Step 3 — Configure API Credentials

Add the following credentials to Google Colab Secrets.

| Secret Name | Description |
|---|---|
| `GEMINI_API_KEY` | Google Gemini API key |
| `VALENCY_TOKEN` | Valency MCP access token |

Obtain credentials from:

- [Google AI Studio](https://aistudio.google.com/)
- [Valency](https://valency.io/)
- [Valency API Documentation](https://docs.valency.io/reference/endpoints/)

Avoid storing API credentials directly in notebook source code.

### Step 4 — Initialize Gemini

```python
from google.colab import userdata
from google import genai

USE_GEMINI = True
MODEL = "gemini-3.5-flash-lite"

GOAL = (
    "Check relief first, then test whether "
    "BSD brightness differences warrant EDS."
)

gemini_client = genai.Client(
    api_key=userdata.get("GEMINI_API_KEY")
)
```

### Step 5 — Upload Experimental Data

Upload the microscopy dataset archive and configure the corresponding file paths.

### Step 6 — Execute the Workflow

Run the notebook cells sequentially.

---

## 15. Notebook Structure

| Colab Cells | Functionality |
|---|---|
| 0–2 | Environment initialization |
| 3–6 | Feature detection and analysis modules |
| 7–9 | Dataset loading |
| 10–12 | BSD decomposition and height reconstruction |
| 13–15 | Interactive 3D visualization |
| 16–19 | Contrast analysis and ROI selection |
| 20–22 | Gemini and Valency literature-assisted orchestration |
| 23–25 | ROI coordinate transformation |
| 26–27 | AFM processing |
| 28–29 | EDS processing |
| 30–31 | Measurement orchestration |
| 32–33 | Experimental configuration |
| 34–35 | Selected ROI execution and result export |
| 36 | Gemini connectivity testing |
| 37–38 | Optional polymer FIRE validation |

---

## 16. Generated Outputs

The workflow produces or supports the generation of:

- SEM survey visualizations
- BSD intensity maps
- Directional gradient maps
- Relative surface height maps
- Interactive 3D reconstructions
- Contrast classification maps
- Annotated regions of interest
- Feature clustering results
- Literature review summaries
- Image-supported measurement ranking tables
- AFM height and quality assessments
- EDS elemental intensity maps
- Acquisition-time recommendations
- Measurement history
- Exportable analysis reports

---

## 17. Key Innovations

### Physics-Informed Feature Discovery

Uses detector physics and directional signal decomposition to generate interpretable microscopy features without requiring a large labeled training dataset.

### Literature-Grounded AI Orchestration

Combines experimental observations with scientific literature retrieved through Valency MCP to support measurement decisions.

### Multimodal Decision Support

Brings together numerical evidence, microscopy image panels, scientific publications, and measurement history.

### Adaptive Measurement Planning

Recommends additional experiments according to unresolved scientific questions and available measurement quality.

### Resource-Aware Characterization

Estimates acquisition time and prioritizes targeted measurements to reduce unnecessary instrument usage.

### Explainable Recommendations

Associates measurement suggestions with specific regions, quantitative evidence, scientific hypotheses, and validation criteria.

---

## 18. Limitations

- BSD-derived surface height requires independent quantitative calibration.
- BSD intensity is sensitive to factors beyond elemental composition.
- Multimodal registration accuracy affects measurement reliability.
- Incomplete AFM coverage limits direct surface comparison.
- Literature retrieval depends on available publications and indexing coverage.
- Gemini recommendations require scientific verification.
- Experimental validation of image-enabled ranking remains pending.
- FIRE validation requires an appropriate registered dataset.
- Acquisition-time estimates depend on instrument-specific conditions.
- Direct hardware control has not been implemented.

The reported AFM and EDS values originate from an earlier archived-data analysis and have not been independently reproduced in the latest reporting run.

---

## 19. Future Improvements

- [ ] Automatic multimodal image registration
- [ ] Quantitative BSD-to-AFM height calibration
- [ ] Uncertainty-aware feature classification
- [ ] Experimental validation of multimodal Gemini ranking
- [ ] Automated FIRE mechanical property analysis
- [ ] Active learning for measurement selection
- [ ] Bayesian optimization of acquisition parameters
- [ ] Information-gain-based measurement ranking
- [ ] Automated instrument-time budgeting
- [ ] Real-time microscope API integration
- [ ] Closed-loop autonomous experimentation
- [ ] Validation across additional material systems

---

## 20. References

### [1] Four-Quadrant BSD Surface Reconstruction

Giardino, M., Menon, D. M. N., & Janner, D. L. (2023).

*Regularization techniques for 3D surface reconstruction from four quadrant backscattered electron detector images.*

Ultramicroscopy, 250, 113746.

[https://doi.org/10.1016/j.ultramic.2023.113746](https://doi.org/10.1016/j.ultramic.2023.113746)

### [2] Polymer Mechanical Characterization

Sweers, K. K. M., van der Werf, K. O., Bennink, M. L., & Subramaniam, V. (2012).

*Spatially resolved frequency-dependent elasticity measured with pulsed force microscopy and nanoindentation.*

Nanoscale, 4, 2072–2077.

[https://doi.org/10.1039/C2NR12066F](https://doi.org/10.1039/C2NR12066F)

### Technical Documentation

- [Google Gemini API](https://ai.google.dev/gemini-api/docs)
- [Valency MCP Documentation](https://docs.valency.io/reference/endpoints/)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Scikit-image](https://scikit-image.org/)
- [SciPy](https://scipy.org/)
- [Plotly](https://plotly.com/python/)

---

## 21. Conclusion

This project demonstrates a pathway toward intelligent, adaptive, and scientifically grounded microscopy.

By combining physics-based reconstruction, automated feature discovery, multimodal characterization, scientific literature retrieval, and AI-driven measurement planning, the workflow helps microscopists determine:

- **What features are present?**
- **What physical mechanisms could explain them?**
- **Which measurement should be performed next?**
- **Where should the measurement be performed?**
- **How much acquisition time may be required?**
- **When is sufficient evidence available to conclude the investigation?**

The long-term vision is a closed-loop scientific discovery system capable of progressively reducing experimental uncertainty while optimizing instrument time and characterization resources.

---

**Developed for the FusionScope Hackathon — Find It, Measure It.**

---

## How to run

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/msunda17/adaptive-microscopy/blob/main/adaptive_phy_llm_microscopy.ipynb)

One notebook, `adaptive_phy_llm_microscopy.ipynb`, runs both routes on one sample at a time:

- **Route 1, physics-based rules** (`support/qd_workflow/`): frames from the SE and BSD survey, the contrast behind each (shape, composition or both), a tool (AFM, EDS or FIRE) and a written prediction, from rules of physics and simple statistics.
- **Route 2, Gemini planner** (`support/qd_workflow/route2_llm.py`, `route2.py`): the same frames, ranked by Gemini with literature from Valency MCP, each with a tool and a written prediction.
- **One check for both:** predictions are written before any AFM, EDS or FIRE map is read; the same verdict rules grade both routes, side by side (`results/routes_comparison_<sample>.csv`).

### Layout
```
adaptive_phy_llm_microscopy.ipynb   the notebook: run this
support/
  qd_workflow/                      code for both routes and the check
  tools/                            helper that rebuilt route 2 from the original LLM notebook
  requirements.txt
```
Run the notebook from the repository's top folder; results go to `results/`.

### In Colab (opened from this repository)
1. Open the notebook with the badge above.
2. Add `GEMINI_API_KEY` and `VALENCY_TOKEN` in Colab Secrets (key icon on the left) and switch on notebook access for both.
3. In the **Setup** form: `DATA_DRIVE_ID` already holds the challenge data ZIP's Drive file ID. Pick the sample and route.
4. **Runtime › Run all.** The Setup cell clones this repository for the code, downloads and unpacks the data, and installs what route 2 needs. The last cell downloads route 2's saved answers.

The repository must be public for Colab to clone it. Otherwise tick `MOUNT_DRIVE` and point `REPO` at a copy in your Drive.

### On your own computer
```
pip install -r support/requirements.txt "mcp>=1.29,<2" "google-genai>=1,<3" "httpx>=0.28,<1"
QD_DATA=/path/to/unpacked/data QD_SAMPLE="Brass" QD_ROUTE=both jupyter lab adaptive_phy_llm_microscopy.ipynb
```
Samples: `Brass`, `Polymer, fine area`, `Wire, 60 µm`. Keys come from the environment (`GEMINI_API_KEY`, `VALENCY_TOKEN`). Without a key, route 2 uses its saved replies (`results/route2_report_<sample>.json`) or its own local rule.

### Data
The FusionScope challenge data is an internal review package. The data, results and route 2's saved replies are never committed; the notebook only holds the data's Drive download ID (see `.gitignore`). Survey images go to Gemini only if `SEND_IMAGES` is switched on, which needs Quantum Design's agreement.
