# Future work

[← ecg12-afib README](../README.md)

**Bulk inference.** The DAILY job scores one day's roughly 100 electrocardiograms (ECGs) on the
driver; larger backlogs would need the scoring spread over workers, for example with Spark or Ray.

**Unity Gateway.** The endpoints log their requests through AI Gateway (legacy). Databricks' newer
[Unity Gateway](https://docs.databricks.com/aws/en/unity-gateway/) has its own
[inference tables](https://docs.databricks.com/aws/en/ai-gateway/inference-tables) for its model
services; moving to it depends on whether a model service can front custom-model endpoints such as
these (not checked).

**Other ECG classifiers and real-world inputs** belong in their own projects under `projects/`,
each with its own bundle, README and tests. This project keeps to the two-model triage → AFib
(atrial fibrillation) cascade. A copy of `projects/ecg12-afib/` is a good starting point: give the copy its own
bundle name (`bundle.name` in `databricks.yml`; the bundle's workspace folder is named after it, and
that folder decides which jobs and dashboard a deploy updates) and its own names
([Adapt it to your own project](adapt.md)).

- Other ECG patterns: other rhythms, conduction abnormalities or other waveform signatures.
- Real-world inputs: for example ECG records in the FHIR (Fast Healthcare Interoperability
  Resources) format, or training on PTB-XL, a public dataset of 12-lead ECGs.
