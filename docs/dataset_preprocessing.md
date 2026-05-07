# Dataset Download and Preprocessing

This note records where the raw/processed public datasets come from and how to
turn them into the AnnData/graph files consumed by the current SAPG evaluation
scripts. Paths are relative to the repository root unless noted otherwise.

## Common Notes

- The historical `data_clean.ipynb` notebooks still contain old absolute paths
  such as `/ailab/user/sunjianle-hdd/integration27/...`. Replace those with
  repo-local paths before executing the notebooks.
- The notebooks are easiest to run interactively, but they can also be executed
  with:

```bash
jupyter nbconvert --execute <dataset>/data_clean.ipynb --to notebook --inplace
```

- Model runs generally need two levels of data:
  - cleaned modality files, for example `RNA_counts_qc.h5ad` and
    `ATAC_counts_qc.h5ad`;
  - GLUE-ready preprocessed files, for example `rna-pp.h5ad`,
    `atac-pp.h5ad`, and `guidance.graphml.gz`.

## Muto-2021

### Download

The dataset is the GLUE Muto-2021 human kidney RNA/ATAC dataset. The legacy GLUE
data table in this repo points to:

- `Muto/Muto-2021-RNA.h5ad`:
  `http://ftp.cbi.pku.edu.cn/pub/GLUE/dataset/Muto-2021-RNA.h5ad`
- `Muto/Muto-2021-ATAC.h5ad`:
  `http://ftp.cbi.pku.edu.cn/pub/GLUE/dataset/Muto-2021-ATAC.h5ad`

The original study is Muto et al. 2021, with GEO accession
`GSE151302`.

### Clean and Preprocess

Historical notebook:

```bash
jupyter nbconvert --execute Muto/data_clean.ipynb --to notebook --inplace
```

Before running, update the notebook inputs to:

```text
Muto/Muto-2021-RNA.h5ad
Muto/Muto-2021-ATAC.h5ad
```

The cleaning notebook writes QC/gene-activity/evaluation files such as:

```text
Muto/RNA_counts_qc.h5ad
Muto/ATAC_counts_qc.h5ad
Muto/ATAC_gas.h5ad
Muto/feature_aligned.h5ad
```

For the current best-run wrapper, the model-ready files are:

```text
Muto/rna-pp.h5ad
Muto/atac-pp.h5ad
Muto/guidance.graphml.gz
Muto/feature_aligned.h5ad
```

`eval/run_best_muto.py` defaults to `Muto/` as `--preprocessed-dir` and accepts
both hyphen and underscore file names:

```bash
python eval/run_best_muto.py \
  --preprocessed-dir Muto \
  --feature-aligned Muto/feature_aligned.h5ad \
  --output-dir eval/outputs/muto_best
```

## Yao-2021

### Download

The dataset is the GLUE Yao-2021 mouse primary motor cortex RNA/ATAC dataset.
The legacy GLUE data table in this repo points to:

- `Yao/Yao-2021-RNA.h5ad`:
  `http://ftp.cbi.pku.edu.cn/pub/GLUE/dataset/Yao-2021-RNA.h5ad`
- `Yao/Yao-2021-ATAC.h5ad`:
  `http://ftp.cbi.pku.edu.cn/pub/GLUE/dataset/Yao-2021-ATAC.h5ad`

The original data source referenced by GLUE is NeMO, and the original study is
Yao et al. 2021.

Yao preprocessing also needs the mouse GENCODE release M10 all-region GTF:

```text
Yao/gencode.vM10.chr_patch_hapl_scaff.annotation.gtf
```

Download URL:

```text
ftp://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M10/gencode.vM10.chr_patch_hapl_scaff.annotation.gtf.gz
```

Decompress it after download:

```bash
gzip -d Yao/gencode.vM10.chr_patch_hapl_scaff.annotation.gtf.gz
```

### Clean and Preprocess

Historical notebook:

```bash
jupyter nbconvert --execute Yao/data_clean.ipynb --to notebook --inplace
```

Before running, update the notebook inputs to:

```text
Yao/Yao-2021-RNA.h5ad
Yao/Yao-2021-ATAC.h5ad
Yao/gencode.vM10.chr_patch_hapl_scaff.annotation.gtf
```

The cleaning notebook writes:

```text
Yao/RNA_counts_qc.h5ad
Yao/ATAC_counts_qc.h5ad
Yao/ATAC_gas.h5ad
Yao/feature_aligned.h5ad
```

The current Yao best-run wrapper consumes the cleaned files and builds/reuses
cached GLUE inputs. The model-ready/evaluation files currently expected under
`Yao/` are:

```text
Yao/RNA_counts_qc.h5ad
Yao/ATAC_counts_qc.h5ad
Yao/gencode.vM10.chr_patch_hapl_scaff.annotation.gtf
Yao/feature_aligned.h5ad
```

If the direct preprocessed cache is present, these files are also reusable:

```text
Yao/rna-pp.h5ad
Yao/atac-pp.h5ad
Yao/guidance.graphml.gz
```

Current wrapper command:

```bash
python eval/run_best_yao.py \
  --data-dir Yao \
  --feature-aligned Yao/feature_aligned.h5ad \
  --cache-dir runs/yao_baseline_style_cache \
  --output-dir eval/outputs/yao_best
```

## BMMC / NeurIPS 2021 Multiome and CITE-seq

### Download

BMMC uses the public GEO series `GSE194122`, titled "A sandbox for prediction
and integration of DNA, RNA, and proteins in single cells". GEO provides the two
processed H5AD supplementary files:

- `BMMC/GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz`
- `BMMC/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz`

Download from GEO:

```bash
wget -P BMMC ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/suppl/GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz
wget -P BMMC ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194122/suppl/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz
gzip -d BMMC/GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad.gz
gzip -d BMMC/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz
```

BMMC preprocessing also needs:

- Human GENCODE release 38 all-region GTF:
  `BMMC/gencode.v38.chr_patch_hapl_scaff.annotation.gtf`
- HGNC complete set table:
  `BMMC/hgnc_complete_set.txt`

Download URLs:

```text
ftp://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_38/gencode.v38.chr_patch_hapl_scaff.annotation.gtf.gz
https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
```

Decompress the GTF after download:

```bash
gzip -d BMMC/gencode.v38.chr_patch_hapl_scaff.annotation.gtf.gz
```

### Clean and Preprocess

Preferred reproducible script:

```bash
python BMMC/s01_preprocessing.py \
  --multiome BMMC/GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad \
  --cite BMMC/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad \
  --gtf BMMC/gencode.v38.chr_patch_hapl_scaff.annotation.gtf \
  --hgnc BMMC/hgnc_complete_set.txt \
  --output-dir BMMC/s01_preprocessing \
  --sample-frac 0.2 \
  --random-seed 0
```

Historical notebook equivalent:

```bash
jupyter nbconvert --execute BMMC/data_clean.ipynb --to notebook --inplace
```

Before running the notebook, update its old absolute paths to the repo-local
paths shown in the script command above.

The preprocessing script/notebook splits the multiome object into RNA and ATAC,
splits the CITE-seq object into RNA and protein, performs QC, computes ATAC gene
activity, builds the protein-to-gene map, and writes sampled files for trimodal
training/evaluation:

```text
BMMC/s01_preprocessing/RNA_counts_qc.h5ad
BMMC/s01_preprocessing/RNA_multiome_qc.h5ad
BMMC/s01_preprocessing/RNA_cite_qc.h5ad
BMMC/s01_preprocessing/RNA_counts_qc_sampled.h5ad
BMMC/s01_preprocessing/ATAC_counts_qc_sampled.h5ad
BMMC/s01_preprocessing/ATAC_gas_sampled.h5ad
BMMC/s01_preprocessing/protein_counts_qc_sampled.h5ad
BMMC/s01_preprocessing/feature_aligned_sampled.h5ad
BMMC/s01_preprocessing/feature_aligned_bimodal_sampled.h5ad
BMMC/s01_preprocessing/protein_gene_map.tsv
```

The current trimodal evaluation wrapper uses those sampled files plus a reusable
GLUE-preprocessed cache:

```text
BMMC/s11_long_search/preprocessed/rna_pp.h5ad
BMMC/s11_long_search/preprocessed/atac_pp.h5ad
BMMC/s11_long_search/preprocessed/prot_pp.h5ad
BMMC/s11_long_search/preprocessed/guidance.graphml.gz
```

Current wrapper command:

```bash
python eval/run_best_bmmc_trimodal.py \
  --rna BMMC/s01_preprocessing/RNA_counts_qc_sampled.h5ad \
  --atac BMMC/s01_preprocessing/ATAC_counts_qc_sampled.h5ad \
  --prot BMMC/s01_preprocessing/protein_counts_qc_sampled.h5ad \
  --gtf BMMC/gencode.v38.chr_patch_hapl_scaff.annotation.gtf \
  --protein-gene-map BMMC/s01_preprocessing/protein_gene_map.tsv \
  --feature-aligned BMMC/s01_preprocessing/feature_aligned_sampled.h5ad \
  --preprocessed-dir BMMC/s11_long_search/preprocessed \
  --output-dir eval/outputs/bmmc_trimodal_best
```

## Source References

- GLUE dataset table in this repo: `docs/legacy_glue/data.rst`
- GLUE project: `https://github.com/gao-lab/GLUE`
- BMMC GEO record: `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122`
- GENCODE human release 38:
  `https://www.gencodegenes.org/human/release_38.html`
- GENCODE mouse release M10:
  `https://www.gencodegenes.org/mouse/release_M10.html`
- HGNC downloads:
  `https://www.genenames.org/download/`
