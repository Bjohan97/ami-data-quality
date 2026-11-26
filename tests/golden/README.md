# Golden files (regression snapshots)

Outputs of the pipeline on fixed **synthetic** datasets, used by `test_REG_04_golden_snapshot`.

They protect the legacy-mode KPI and the new-mode KPI against silent changes. If a change in the
code legitimately changes these outputs:

1. explain why in the commit message;
2. regenerate the files and review the diff line by line;
3. commit the code change and the new golden files together.

Values of `reg01_*` are also checked by hand in `test_REG_01_legacy_interval_kpi_by_hand`.
