# Getting access to EMBED Open Data

Checked December 2026. The terms may change, so always check the official pages:
[HITI Lab download instructions](https://docs.hitilab.com/docs/datasets/embed/open-data-download) ·
[AWS Open Data registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/) ·
[EMBED_Open_Data on GitHub](https://github.com/Emory-HITI/EMBED_Open_Data)

* The open release is 20% of EMBED (about 22k patients, 76k exams, 480k 2D + C-view images, about 2.5 TB of DICOM) in `s3://embed-dataset-open` (us-west-2).
* The bucket is **not** anonymously readable. Requests without credentials return `AccessDenied`.

## Steps
1. Create an account on the **HITI Lab Data Portal** (https://data.hitilab.com/).
2. Read the **EMBED Open Data Use Agreement** (non-commercial research; no redistribution of the images).
3. Submit an **EMBED Open Data application** in the portal. HITI Lab approves it, asks for changes, or denies it. No turnaround time is published.
4. After approval you receive an **AWS Access Key ID + Secret Access Key**, valid for **90 days**. You do **not** need your own AWS account.
5. In Colab, store them as Secrets `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (see `notebooks/00_setup_and_data.ipynb`).

## What this project downloads
Only the tables and the DICOMs needed for Task A (≈3.4k images) and Task B (≈22k images), not the full 2.5 TB. Each DICOM is converted to a PNG and deleted right away, so the final local footprint is a few GB.

Because access expires after 90 days, run stage `s2` early. The PNG archives saved to Google Drive let you keep training after the keys expire.
