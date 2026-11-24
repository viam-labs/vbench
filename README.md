# vbench

Benchmark workflow

## Upload the OMTS workcell

With the Viam CLI authenticated to the destination organization, run:

```sh
make upload-omts-workcell ORG_ID="$ORG_ID"
```

This uploads an organization-scoped `archive` package named `omts-workcell`, not a public registry item. The default version is `0.1.1`; set `OMTS_WORKCELL_VERSION` when publishing a new revision. Pin that version in the fragment and set the world’s `usd_stage` to `${packages.archive.omts-workcell}/workcell.usda`.

[`omts/fragment.json`](omts/fragment.json) is the production OMTS simulation fragment. It pins the archive to `0.1.1` and uses the uploading organization’s package ID, so machines using it must have access to that archive. The fragment adds the UR5e, 2F-85, cameras, and primitive billet separately from the stage. Its planner boxes mirror the table, CNC, and vise colliders; keep them in sync if the stage geometry changes. The CNC's parked L-shaped cover leaves the vise bay open from above.
