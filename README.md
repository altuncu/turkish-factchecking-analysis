# Fact-Checking in Türkiye: A Large-Scale Computational Analysis of Institutional Practices and Content

Code, configuration, manual validation annotations, derived result tables, and paper sources for the study
comparing four groups of fact-checking sources:

| Group | Sources |
|---|---|
| `TR-IFCN` | Teyit, Doğrula, Doğruluk Payı (IFCN signatories) |
| `TR-nonIFCN` | Malumatfuruş, Yalansavar, Günün Yalanları |
| `TR-State` | Centre for Countering Disinformation (DMM) bulletins |
| `EN-FCN` | 39 English-language members of the IFCN and/or EFCSN (reference group; `EN-IFCN` in the pipeline outputs) |

## Repository content

- `analysis/` – analysis pipeline (`src/`), helper tools (`tools/`), configuration (`config/`), figure script
  (`make_figures.py`), and result tables (`outputs_v3/tables/`, CSV and LaTeX). See [analysis/README.md](analysis/README.md).
- `validation/` – manual annotation of semantic claim matches and the resulting precision estimates.
- `figures/` – figures of the paper and supplement.
- `paper.tex`, `supplement.tex`, `main.bib` – paper sources (journal template files `elektr.cls`, `elksty.tex`).

## Data

The input datasets are not included and must be placed in `data/`:

- `FACTurk.csv` – [FACTurk](https://doi.org/10.1109/SIU71813.2026.11636583)
- `FACTors.csv` – [FACTors](https://doi.org/10.1145/3726302.3730339)
- `dmm.parquet` – DMM bulletins ([Hugging Face](https://huggingface.co/datasets/iletisim/dezenformasyon-bultenleri))

The full texts of the fact-checking reports are not redistributed for copyright reasons; they can be retrieved
from the report URLs included in FACTurk and FACTors. For the same reason, the two result tables containing
full-text excerpts (`sentiment_actor_sentences`, `topic_representative_docs`) are omitted.

## Contact

Enes Altuncu, Department of Computer Engineering, Istanbul University-Cerrahpaşa.
