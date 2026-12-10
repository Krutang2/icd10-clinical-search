# ICD-10-CM FY2026 code file

`icd10cm_codes_2026.txt` is the CMS/CDC FY2026 ICD-10-CM "codes" file (valid billable codes only,
in tabular order). It is U.S. government public-domain data.

- 74,719 lines = 74,719 billable codes = 74,719 documents in this project.
- Format: the code (no dot, e.g. `I214`) left-justified in an 8-character field, then the long description.

If the file is missing, download the FY2026 ICD-10-CM code descriptions zip from CMS
(https://www.cms.gov/medicare/coding-billing/icd-10-codes, "2026 ICD-10-CM" section, "Code Descriptions in
Tabular Order") or from the CDC NCHS FTP site
(https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2026/), unzip it, and copy
`icd10cm_codes_2026.txt` into this folder.

# ICD-10-CM FY2026 tabular list and alphabetic index (for the enriched documents)

`icd10cm_tabular_2026.xml` (tabular list) and `icd10cm_index_2026.xml` (alphabetic index to diseases and
injuries) are the official CDC NCHS FY2026 ICD-10-CM XML files, same June 2025 release as the codes file.
They are U.S. government public-domain data. `src/enrich.py` uses them to append each code's inclusion terms,
"includes" notes and index terms to its description.

- Source: https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2026/ , file
  `icd10cm-table and index-2026.zip`. Unzip it and copy `icd10cm-tabular-2026.xml` and `icd10cm-index-2026.xml`
  into this folder as `icd10cm_tabular_2026.xml` and `icd10cm_index_2026.xml`.
