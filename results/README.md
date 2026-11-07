# Manuscript result reference

The result values in this directory follow the supplied manuscript
`21142_ChunkTrust_Adapting_Exec.pdf` (SHA-256
`19d3e92d9c19ba55a8b445d4bb1f02087e91ebce5892704704f34d4e5c9f5401`).
The manuscript's main-text results are the authoritative reference.

- [paper_tables.json](paper_tables.json): printed table and figure aggregates,
  with page references. It covers Tables 1–4 (including 2A/2B), Figure 4, and the
  relevant detailed results in Tables 7–16.
- [paper_summary.json](paper_summary.json): compact benchmark and RTC references.
- [source_ledger.json](source_ledger.json): source-PDF identity and exported-file hashes.

Every export is labeled `paper_reported_aggregate`. These are manuscript
transcriptions, not recomputed trial records. Episode identities, per-episode
success labels and reconstructed confidence intervals are not included.
Table 3's episode wall times cover successful episodes only. Table 12's local
QHA runtime cohort is separate from the held-out success cohort in Table 7.

From the repository root:

```bash
python scripts/summarize_results.py --output outputs/paper_summary.json
```

To compute a summary of your own independently recorded episodes:

```bash
python scripts/summarize_results.py --episodes /path/to/episodes.csv --output outputs/my_run_summary.json
```

That output is labeled `episode_recomputed` and uses the supplied observations.
RTC observation age follows Appendix D.2: compute each episode's mean age,
then average episodes within tasks and tasks equally. Waiting percentage remains
total waiting time divided by total physics time.
