# vbench

POC of our benchmark runner + publish flows.

## What's in this repo

- `./omts`, `./task`, `./example`: machine tending workcell fragment, scorer module, and reference implementation
- `./task-clutter-pick`: clutter-pick benchmark (`assets/fragment.json`, `task/`, `reference/`)
- `./task-connector-plug`: connector-assembly benchmark (`assets/fragment.json`, `task/`, `reference/`)
- `./site`: Astro static site generator (`suites/`, `tasks/`, `scores/{suite}/{entry}/`)

## Tasks & Suites

### Update a fragment

- to update a fragment config, paste the JSON on the web or use the Viam MCP (`CLI` can't edit fragments directly)
- to update the OMTS USD package, `cd omts && ORG_ID=... make upload-package`

### Run a benchmark

1. create a robot and add the task's fragment (e.g. [machine-tending-workcell](https://app.viam.com/fragment/bde2370f-9f82-458a-9cb6-4b281eae8117), [vbench-clutter-pick](https://app.viam.com/fragment/b167bd86-63d6-428c-ad46-e1933dad552e), or [vbench-connector-plug](https://app.viam.com/fragment/69e6afd8-7625-4442-8c2f-df03faccdd3f))
2. create or hot-reload a submission module implementing a `{"command": "pick"}` DoCommand on a generic component named `pick`
3. add the task's scorer module as a generic component named `task`
4. call `{"command": "batch", "n": 5}` on `task` to run and score your submission
   - pass an optional `"capture"` object (`{"command": "batch", "n": 5, "capture": {"output_dir": "runs/episodes", "upload": {"dataset_id": "..."}}}`) to record synchronized MP4 episode videos via `viam-labs:isaac-sim:world`

### Add a benchmark entry to the static site

1. create `site/scores/<suite-slug>/<entry-slug>/entry.json` describing the policy (one of `reference`, `finetuned`, or `base`):
   ```json
   {
     "policy": {
       "kind": "reference",
       "module": {
         "name": "awinter/omts-example",
         "url": "https://app.viam.com/module/awinter/omts-example"
       }
     }
   }
   ```
   For ML policies:
   - `"kind": "finetuned"` with `model`, `base_model`, and `inference_module` (`{ "name": "...", "url": "https://..." }`)
   - `"kind": "base"` with `base_model` and `inference_module`
2. save raw `{"scores": [...]}` output from `{"command": "batch"}` directly to `site/scores/<suite-slug>/<entry-slug>/<task-slug>.json`

### Deploy the static site

- locally: `cd site && npm run dev`
- build check: `cd site && npm run build`
- to prod: push to GitHub, Netlify rebuilds

### Add a new task or suite

1. create `task-<name>/{assets,task,reference}` (cloning `reset`, `run`, `eval`, and `batch` in `task/main.py`)
2. add `site/tasks/<task-slug>.json` (supports `preview_video` and `preview_image`) and list `<task-slug>` under `tasks` in `site/suites/<suite-slug>.json`
