# AI Use Disclosure

This file has the same content as the *AI Use Disclosure* section of each report.

## A1 — Breast Cancer Diagnosis

I used Claude (Anthropic, model `claude-sonnet-5-5`, via claude.ai) for this task. Claude wrote all notebook code
(EDA, pipelines, tuning, threshold study, feature-importance and ablation cells), executed the notebook in a cloud
CPU environment, and drafted every section of the report from the notebook outputs, including the analysis and
interpretation. The numbers in the report were copied from the executed notebook `A1_notebook.ipynb`, which can be
re-run from top to bottom to reproduce them. [Student: describe here how you reviewed and verified this work.]
I take full responsibility for this work.

## B3 — Clothing Review Star Ratings

I used Claude (Anthropic, model `claude-sonnet-5-5`, via claude.ai) for this task. Claude wrote all notebook code
(cleaning, EDA, the ColumnTransformer/TF-IDF pipeline, model tuning, ablation, 3-class re-framing and error
analysis), executed the notebook in a cloud CPU environment, and drafted every section of the report from the
notebook outputs, including the analysis and interpretation. The numbers in the report were copied from the
executed notebook `B3_notebook.ipynb`. [Student: describe here how you reviewed and verified this work.]
I take full responsibility for this work.

## C3 — Image Captioning

I used Claude (Anthropic, model `claude-sonnet-5-5`, via claude.ai) for this task. Claude wrote all notebook code
(caption preprocessing, EfficientNet-B0 feature caching, the merge and attention decoders, training loop, greedy
and beam-search decoding, BLEU evaluation and error analysis), executed the notebook on a CPU-only cloud machine,
and drafted every section of the report from the notebook outputs, including the analysis and interpretation.
The numbers in the report were copied from the executed notebook `C3_notebook.ipynb`. The attention model
follows Xu et al. (2015); no public code was copied. [Student: describe here how you reviewed and verified
this work.] I take full responsibility for this work.

## Repository

The README, `requirements.txt`, data READMEs and the LaTeX report template (`report_common/`) were also written
by Claude. Every commit in this repository was made by Claude during this work session.
