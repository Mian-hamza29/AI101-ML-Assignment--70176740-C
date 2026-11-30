# AI-101 Machine Learning Assignment — Three Data Modalities

| Field | Value |
|---|---|
| Name | [Student Name] |
| Roll number | 70176740 |
| Section | [Section] |
| Course | Introduction to Artificial Intelligence (AI-101), Fall 2026, The University of Lahore |
| Instructor | Dr. Muhammad Awais |

## Graded tasks

| Pool | Task | Notebook | Report |
|---|---|---|---|
| A — Numerical | **A1** Breast cancer diagnosis | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [70176740_A1_Report.pdf](A1_Breast_Cancer/report/70176740_A1_Report.pdf) |
| B — Numerical + text | **B3** Clothing review star rating | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [70176740_B3_Report.pdf](B3_Clothing_Reviews/report/70176740_B3_Report.pdf) |
| C — Sequence-to-sequence | **C3** Image captioning | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70176740_C3_Report.pdf](C3_Image_Captioning/report/70176740_C3_Report.pdf) |

Bonus tasks: none.

AI tools were used. See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

## Repository layout

```
├── README.md
├── AI_DISCLOSURE.md
├── requirements.txt
├── report_common/            shared LaTeX preamble (two-column template) and student details
├── A1_Breast_Cancer/
│   ├── A1_notebook.ipynb     executed, with outputs
│   ├── A1_notebook.py        same notebook in jupytext "percent" format (easy to diff)
│   ├── figures/
│   ├── report/               PDF report + source/ (.tex)
│   └── data/README.md
├── B3_Clothing_Reviews/      same layout
└── C3_Image_Captioning/      same layout
```

## How to run

```bash
pip install -r requirements.txt
# put each task's data in <task>/data/ as described in <task>/data/README.md
cd A1_Breast_Cancer && jupyter nbconvert --to notebook --execute A1_notebook.ipynb
```

Run each notebook from its own task folder, because paths such as `data/` and `figures/` are relative to it.
Every notebook fixes `SEED = 42` (NumPy, scikit-learn, PyTorch).

| Task | Hardware used | Run time |
|---|---|---|
| A1 | cloud VM, 2 vCPU, no GPU | < 1 min |
| B3 | cloud VM, 2 vCPU, no GPU | ~27 min (LightGBM tuning is 17 min of it) |
| C3 | cloud VM, 2 vCPU, no GPU (CPU-only PyTorch) | ~20 min feature extraction (once, cached) + 4 min merge + 26 min attention training |

Reports are compiled with `pdflatex` from `<task>/report/source/`; fill in `report_common/student_info.tex` first.

## Datasets

* A1: Breast Cancer Wisconsin (Diagnostic), UCI id 17, via `sklearn.datasets.load_breast_cancer`
* B3: Women's E-Commerce Clothing Reviews, Kaggle `nicapotato/womens-ecommerce-clothing-reviews`
* C3: Flickr8k, Kaggle `adityajn105/flickr8k` (official split files from `jbrownlee/Datasets`)

Datasets, cached features and model checkpoints are not committed.
