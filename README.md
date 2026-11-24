# vbench

Benchmark workflow

## Upload the OMTS workcell

With the Viam CLI authenticated to the destination organization, run:

```sh
make upload-omts-workcell ORG_ID="$ORG_ID"
```

This uploads an organization-scoped `archive` package named `omts-workcell`, not a public registry item. The default version is `0.1.0`; set `OMTS_WORKCELL_VERSION` when publishing a new revision. Pin that version in the fragment and set the world’s `usd_stage` to `${packages.archive.omts-workcell}/workcell.usda`.
