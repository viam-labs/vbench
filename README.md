# vbench

Benchmark workflow

## Upload the OMTS workcell

With the Viam CLI authenticated to the destination organization, run:

```sh
make upload-omts-workcell ORG_ID="$ORG_ID"
```

This uploads an organization-scoped `archive` package named `omts-workcell`, not a public registry item. The default version is `0.1.2`; set `OMTS_WORKCELL_VERSION` when publishing a new revision. Pin that version in the fragment and set the world’s `usd_stage` to `${packages.archive.omts-workcell}/workcell.usda`.

[`omts/fragment.json`](omts/fragment.json) adds the UR5e, 2F-85, cameras, and primitive billet separately from the stage. The planner uses static boxes for the table, CNC shell, and vise, and [`omts/cnc-cover.urdf`](omts/cnc-cover.urdf) for the two panels that move with the cover joint. Keep these collision models in sync with the stage.

## Operate the CNC cover in simulation

Upload archive `0.1.2`, apply the updated fragment, and restart the Isaac Sim module to load the new stage. The cover starts open. Call `MoveToJointPositions` on `cnc-cover` with `{"positions":{"values":[0]}}` to open or `{"positions":{"values":[-400]}}` to close. `GetJointPositions` reports travel in millimeters.

Before moving the cover, park the UR5e outside the full door sweep and stop any robot motion. The home pose is not a verified standby pose. Direct joint commands do not collision-plan or interlock with the UR5e; wait for the cover motion to finish before planning the next arm move.

## OMTS task module

The `awinter:omts-task:task` Generic component accepts `DoCommand` requests with a `command` field. Unrecognized extra fields are ignored.

| Command | Fields | Result |
| --- | --- | --- |
| `reset` | `seed` (default `0`) | `{}` |
| `trigger` | None | `{}` |
| `eval` | None | `{"pass": bool, "distance": float, "settled": bool}` |
| `run` | `seed` (default `0`) | One score after reset, trigger, and eval finish |
| `batch` | `seed` (default `0`), `n` (default `1`) | `{"scores": [...]}` after `n` sequential runs with the same seed |

`batch` keeps one `scores` entry per attempt, in order. If reset, trigger, or eval raises, that entry is `{"pass": false, "error": {"type": "RuntimeError", "message": "missed grasp"}}` (with the actual exception type and message), and the next attempt starts. Error entries omit `distance` and `settled` because no score was produced. Invalid requests and cancellation of the whole batch still propagate.

Configure the module on a machine with Generic components named `sim-world` (Isaac Sim) and `pick` (a blocking `{"command":"pick"}` handler). `reset` only moves `raw_stock`; it does not reset the arm or cover. The seed determines the infeed X/Y offsets within ±50 mm.

`eval` measures the billet center’s 3D distance to the vise target in meters. `pass` means the distance is below 38.1 mm; `settled` separately reports whether the sampled poses stayed within 1 mm and 1° of the initial sample over 100 ms.

### Known-pose pick example

Build the private example module with `make -C example module.tar.gz`. Deploy `awinter:omts-example` to the OMTS simulator and add a Generic component named `pick` with model `awinter:omts-example:pick`. It depends on `sim-world`, `cnc-cover`, `gripper`, and the built-in motion service (`builtin`). Leave the cover fully open and stationary during the run.

The blocking `{"command":"pick"}` reads the simulated billet pose, then uses planned arm motion and the gripper to place the billet on the vise. It assumes the benchmark reset has left the billet flat and aligned to the world axes. It does not teleport the billet or score the attempt; use the task module's `{"command":"run","seed":0}` for reset → pick → eval.

## Leaderboard site

Add each task as `site/tasks/<slug>.json`, with a `title`, a Markdown `description`, and a Viam `fragment_url`. The task appears on the home page and at `/task/<slug>`. For a preview, put an image in `site/public/` and add `"preview_image": {"src":"/filename.png","alt":"Description of the image"}` to the task JSON. An HTTP(S) image URL also works.

Task previews keep their original aspect ratio in a side column on wide screens. On narrow screens, they appear below the description and fragment button as a centered 16:7 crop.

Put batch result files in `site/scores/<slug>/`, using `site/scores/omts-pick/omts-example.json` as the format: a `module` URL and a `scores` array. Use a distinct filename per batch (for example, `my-module-run-1.json`). Batches with the same module URL are combined within each task; errors count as failed attempts.

Use Node.js 22.12 or later. From the repository root:

```sh
cd site
npm ci
npm run dev
```

Open `http://localhost:4321`. `npm run build` generates the static site in `site/dist/`. Netlify reads the root `netlify.toml`, which sets `site` as the base directory, runs `npm run build`, and publishes `dist`.
