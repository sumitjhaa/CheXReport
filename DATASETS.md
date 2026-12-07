# Datasets used in the three papers

What each paper trains and tests on, and how you can get it. Counts are the papers' own; where the official count differs, both are given. Links and access terms were checked on 2026-12-07.

**P1** = MultiFusionNet · **P2** = CNN-O-ELMNet · **P3** = RL-ACRGNet

| Dataset | Used in | What's in it | How to get it | Terms |
|---|---|---|---|---|
| [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | P1, part of Cov-Pneum | CXRs: COVID-19, normal, viral pneumonia, lung opacity | Kaggle (free account) | Cite the papers listed on the page |
| [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | P1, part of Cov-Pneum | Children's CXRs, pneumonia or normal (Kermany et al., 2018) | Kaggle; the original is on [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2) | CC BY 4.0 |
| [COVIDx CXR](https://github.com/lindawangg/COVID-Net) | P1, part of Cov-Pneum | COVID-Net's benchmark, assembled from several public sources | Instructions in the COVID-Net repository | Each source keeps its own licence |
| [DarkCovidNet data](https://github.com/muhammedtalo/COVID-19) | P1, external test | 1,125 CXRs: COVID-19, pneumonia, no finding | GitHub | See the repository |
| [Rahimzadeh & Attar data](https://github.com/mr7495/covid19) | P1, external test | 15,085 CXRs | GitHub | See the repository |
| [SIIM-ACR Pneumothorax](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation) | P2 | 1024×1024 DICOM CXRs with pneumothorax masks: 12,047 training images, 2,669 with pneumothorax (P2 says 12,051 and 2,668) | Kaggle competition page; accept the competition rules first | Competition terms |
| [TB Chest X-ray Database](https://ieee-dataport.org/documents/tuberculosis-tb-chest-x-ray-database) | P2 | 3,500 TB and 3,500 normal CXRs in the current release (an earlier Kaggle release had 700 TB) | IEEE DataPort or [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) | Credit the authors (Rahman et al., IEEE Access 2020) |
| [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) | P2 | Chest CT from 1,010 patients (1,018 scans), nodules marked by four radiologists | The Cancer Imaging Archive (TCIA) | CC BY 3.0, plus TCIA's required acknowledgement |
| [BrixIA](https://brixia.github.io) | P2 | 4,703 COVID-19 CXRs with Brixia scores (P2 says 4,707), plus 150 scored by five radiologists | Register and accept the Research Use Agreement; the download link arrives by email | Research use only: no sharing, no derivatives, not for patient care |
| [IU-Xray (Indiana University, Open-i)](https://openi.nlm.nih.gov/faq) | P3 | CXRs with reports. The common subset has 7,470 images and 3,955 reports (official: 8,121 images, 3,996 reports) | The US National Library of Medicine's Open-i service | Mirrors list CC BY-NC-ND 4.0, citing Open-i; check before redistributing |
| [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/) | P3 | CXRs with free-text reports from Beth Israel Deaconess, Boston: 377,110 images, 227,835 studies (P3 quotes 473,057 images and 206,563 reports) | PhysioNet: become a credentialed user (this includes CITI "Data or Specimens Only Research" training), then sign the data use agreement. A JPEG copy exists: [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) | PhysioNet Credentialed Health Data License 1.5.0: research only, no re-identification, no sharing |

## Notes

- **Start MIMIC-CXR access early.** Credentialing needs a training course and an approval step before you can download anything.
- **Keep the data out of git.** BrixIA and MIMIC-CXR forbid sharing, IU-Xray's licence probably forbids derivatives, and this repository's remote is public.
- **Merged datasets can teach shortcuts.** P1's Cov-Pneum merges three sources. If the classes are mixed differently in each source, a model can learn the source instead of the disease. See [P1 §8](papers/1-multifusionnet/EXPLAINED.md#8-reading-it-critically).
- **Use the same splits to compare.** P3 says it follows Nguyen et al. (2021) for splits and pre-processing. Its baselines' numbers come from their own papers, which used their own splits.
