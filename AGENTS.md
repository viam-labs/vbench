avoid storing code on a remote sim machine that can get lost when the machine goes away. ideally most remote things will come from git and get shipped to remote, rather than intermittently syncing them from remote to git. things that are truly ephemeral can be remote only.

in Viam Isaac Sim sandbox containers, `viam-server` receives `LD_LIBRARY_PATH=/usr/local/nvidia/lib64`, but `rdk:service:shell` spawns `/bin/sh` without it. prepend `LD_LIBRARY_PATH=/usr/local/nvidia/lib64` when running GPU processes (`torch`, `jax`, `rollout.py`) via shell commands on a sim machine.
