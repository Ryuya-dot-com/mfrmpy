# A many-facet Rasch analysis of a writing assessment

Open `index.html` in a browser. This single file contains all four interactive figures, their data tables and CSV downloads. It works offline. With JavaScript disabled, the four initial figures and the tables appear in sequence.

| Figure | Question | Page fragment | Static files |
|---|---|---|---|
| 1. Wright map | Where are the examinees relative to the facets and steps? | `#wright` | `wright`, `distribution` |
| 2. Category probabilities | Which scores are likely at a given net predictor? | `#category` | `category`, `expected`, `information` |
| 3. Fit diagnostics | Where does residual variation differ from the model prediction? | `#fit` | `infit`, `outfit` |
| 4. Rater severity | How far apart are two raters on the severity scale? | `#severity` | `severity` |

The figures share one calibration and one palette. Changing a setting leaves the original ratings and fitted values intact. Append a fragment to the file name, for example `index.html#fit`, to open a figure directly. Each static file is available in PDF, PNG and SVG. **Save SVG** exports the active plot. Print the page to include the numerical readout and figure notes. The CSV tables preserve the unrounded values.

## Score probabilities

Choose **Category probabilities** and move the net predictor slider or select a position on the graph. The net predictor is proficiency minus rater severity, task difficulty and criterion difficulty. The table gives all six probabilities at the selected location. At 0 logits the most probable score is 2 (probability 0.358), while the expected score is 2.460.

**Curve** switches between the probabilities, the expected score and Fisher information for a single rating. The latter two curves use the mean and variance of the same six-category distribution, holding the calibration fixed. All three use the same 201 positions from −4 to 4 logits. The dotted lines mark the exact step offsets, which can fall between grid points. At a step the two adjacent scores are equally probable. Use **Predictions** for the full table.

## Fit and severity

**Fit diagnostics** uses 30 examinee measures, four rater severities, two task difficulties and four criterion difficulties. Select a level using the menu or a point on the pathway map. Change the statistic to compare Infit and Outfit without moving the vertical coordinate. Highlighting a facet dims the other points. The table retains every level.

For this equally weighted example, Infit divides the sum of squared residuals by the sum of model variances. Outfit averages the squared residuals after each is divided by its own model variance. Both use individual posterior means. A mean square of 1 provides a reference for descriptive review. It is not a universal decision rule.

**Rater severity** compares two raters who assessed the same work. The difference is the first estimate minus the second. With R4 first and R1 second the difference is +1.156 logits. Reversing the order gives −1.156 logits. This difference describes the fitted locations. No significance test or confidence interval is implied.

## Reading the Wright map

The map places examinees, raters, tasks, criteria and rating scale steps on a common vertical scale in logits. Higher points represent greater estimated proficiency. Higher facet locations represent greater severity or difficulty. A step offset refers to the transition between two adjacent score categories.

The data come from the synthetic writing example in mfrmpy. Four raters scored two essays from each of 30 examinees on four criteria. Each of the 960 ratings ranges from 0 to 5. The model is a many-facet Rasch rating scale model with common steps. Marginal maximum likelihood estimation uses adaptive quadrature and estimates the standard deviation of a shared normal proficiency distribution. Each point is the posterior mean for one examinee.

School, instructional format and year are fictional labels assigned by ID independently of the scores. In the initial view each school-by-format column contains five examinees. Grouping and highlighting leave the fitted values and all counts unchanged. The display supports descriptive comparisons. It does not establish group effects, rater bias or measurement invariance.

### Figure controls

- **Color and shape** identifies one attribute. **Columns** separates the points by a second attribute. Assigning the same attribute to both controls exchanges their roles. **Highlight** uses any remaining attribute. Select **Reset** to restore the initial view.
- **Palette** offers Viridis, Cividis, Magma, Plasma and Classic. Each category has a shape and a direct label. Differences in lightness carry no information about rank or proficiency.
- Select a point or choose an **Examinee** ID to keep the same person in view. With a point in focus, use the arrow keys to move between IDs. Enter or Space selects a point. Escape clears the selection. Small horizontal offsets keep coincident points apart.
- On a narrow screen, **Figure settings** reveals the controls. Scroll horizontally or use **Distribution**, **Examinees** and **Facets and steps**. The logit axis stays visible.
- **Save SVG** retains the grouping, palette, histogram, curve and highlighted group. It omits the individual selection and its guide line. The browser print layout places the map and notes on a landscape page.
- **Estimates** lists 30 examinee measures, 10 facet locations and five step offsets. The tables show three decimal places. Each **CSV** link provides the corresponding values at full stored precision. All downloads contain synthetic data.

The files named `distribution` show the overall histogram, facets and step offsets. The files named `wright` add the examinee points.

### Histogram and kernel density

Each examinee with a finite measure contributes once. Bin boundaries lie at multiples of the bin width, with each bin including its lower endpoint and excluding its upper endpoint. For example, with a width of 0.50 logits, a measure of 0.50 belongs to the bin from 0.50 up to 1.00.

| Horizontal scale | Bar length | Curve coordinate |
|---|---|---|
| Count | Number of examinees in the bin | Density × sample size × bin width |
| Density | Bin count ÷ (sample size × bin width) | Density |

At the initial width, a density of 0.40 corresponds to 0.40 × 30 × 0.50 = 6 on the count scale. Read observed counts from the bars. On the density scale, the total area of the bars is one.

The Gaussian kernel density estimate smooths the individual posterior means. Its spread is distinct from the estimated population standard deviation and from uncertainty about individual proficiency. Scott’s rule gives a bandwidth of *s* × *n*<sup>−1/5</sup>, where *s* is the sample standard deviation and *n* is the number of measures. The initial bandwidth is about 0.50 logits. Change the bandwidth independently of the bin width to check how much a peak depends on smoothing. With fewer than two measures or a range of at most 10⁻⁹ logits, the Python function omits the curve.

## Reproducing the figures in Python

The HTML page works without Python. To reproduce the figures, use the
files from the [0.4.1 release](https://github.com/Ryuya-dot-com/mfrmpy/releases/tag/v0.4.1) together. The example uses
internal plotting functions that can change between versions.

In a fresh virtual environment with Python 3.11–3.14, run

```sh
python -m pip install "mfrmpy[figures] @ https://github.com/Ryuya-dot-com/mfrmpy/releases/download/v0.4.1/mfrmpy-0.4.1-py3-none-any.whl"
```

The figures extra installs Matplotlib 3.8 or later. The package includes NumPy, pandas, SciPy and PyArrow among its dependencies. SciPy supplies the Gaussian kernel density estimate.

Keep `demo.py`, `wright_groups.py`, `companion.py`, `companion.js` and `template.html` together. Run the following commands in that directory. The first command writes the HTML page and 24 static figures, replacing files of the same name in the output directory. The remaining commands install and run the optional tests.

```sh
python demo.py output
python -m pip install "pytest>=8"
python -m pytest -q test_wright_groups.py
```

## Plotting an existing analysis

Place `wright_groups.py` beside your script. A saved analysis supplies the coordinates. To draw the distribution alone, omit the roster.

```python
import mfrmpy as mf
import pandas as pd
from wright_groups import wright_map

analysis = mf.load_project("writing.mfrm")
wright_map(analysis).savefig("distribution.pdf")

roster = pd.read_csv("roster.csv", dtype={"Person": "string"})
fig = wright_map(
    analysis, roster, person="Person", color="School", split="Format",
    distribution="kde", scale="count", binwidth=0.5, adjust=1.0, palette="viridis",
)
fig.savefig("groups.pdf")
```

Use the same person identifiers in the analysis and the roster. A roster might begin as follows.

```csv
Person,School,Format
E01,North,Online
E02,Central,In person
E03,South,Online
```

- With a roster, omit `distribution` for points alone. Use `"histogram"` to add bars or `"kde"` for both bars and the curve. Set `scale="density"` for unit-area bars. The `adjust` argument multiplies Scott’s bandwidth. Palette names are lowercase.
- Repeated rows with identical assignments count once. Conflicting labels for an ID or a roster with no matching IDs raise an error. Blank attributes and unmatched examinees appear under the reserved label `Missing`. Up to four categories plus missing values are available for color and shape. The optional `split` accepts up to four groups including missing values.
- For a partial credit model, specify the level whose steps you want to display with `level`. The function preserves any decision to withhold a common scale. If too many points coincide, omit the roster to show the distribution.
- When the MML analysis flags disconnected rating groups, the function returns the standard map with its warning. The interactive example requires a connected design with distinct rating events. When repeated ratings also block the map, both warnings remain visible. The grouped map uses only person locations available on the standard map.
- The HTML generator embeds identifiers, attributes and individual estimates. Use it only with the bundled synthetic example. Keep real rosters private and consider whether small groups could identify individuals before sharing a figure.
