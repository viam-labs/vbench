# vbench

POC of our benchmark runner + publish flows.

## What's in this repo

- ./omts: the fragment definition, including fragment json and USD / URDF required for the scene
- ./task: the scorer module
- ./example: a module that executes the benchmark task and produces a leaderboard submission json blob
- ./site: static site generator and folders of json scores

## Tasks

### Update the fragment

- to update the fragment itself, paste in the json on the web or use the MCP. (CLI can't do this)
- to update the usd package, `cd omts && ORG_ID=... make upload-package`

### Run a benchmark

1. create a robot and add the [machine-tending-workcell](https://app.viam.com/fragment/bde2370f-9f82-458a-9cb6-4b281eae8117) fragment
1. create a new 'submission' module that implements a `{"command": "trigger"}` DoCommand. (or use ./example)
1. hot reload your submission module to the robot. add its logic runner as a resource named "pick". it must be a generic component model.
1. add the [omts-task](https://app.viam.com/module/awinter/omts-task) module
1. call the `{"command": "batch", "n": 2}` DoCommand on omts-task to run and score your submission
1. grab the json output from the docommand window, and optionally continue below to add it to the static site

### Add a benchmark to the static site

1. grab the json output from 'run a benchmark' above
1. save it to site/scores/<task-slug>/<module-slug>.json
1. add a "module" field to that json file (like the other files in that directory)

### Deploy the static site

- locally: `npm run dev`
- to prod: just push to github, netlify will rebuild

### Add a new task

'Run a benchmark' above guided you through adding a new submission. To add a whole new task:
1. create a new fragment or reuse the current one
1. clone the `reset`, `run` and `eval` methods; modify as needed

The only requirements for a task:
- it can produce a json score object in the right shape
- it can call down to submission resources
