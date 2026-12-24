# EuroEval volunteer GPU worker

This guide is for volunteers who want to contribute GPU time. You do not need to set
project environment variables or provide GitHub, Hugging Face, or Upstash credentials.
EuroEval maintainers should use the [volunteer worker operations
guide](VOLUNTEER_WORKER_OPERATIONS.md) instead.

A worker claims one compatible model/language evaluation at a time, downloads the
model and datasets, and uploads records to private staging. The broker skips existing
results for matching result identities, regardless of EuroEval version or movement of
the model's `main` branch. Historical results without revision metadata can be reused.
The worker evaluates only missing official result identities. It does not publish
results directly to the public leaderboard.

## Contributor quick start

You need a Linux x86_64/amd64 or ARM64/aarch64 computer with an NVIDIA GPU, an NVIDIA
[driver](https://www.nvidia.com/en-us/drivers/) compatible with the image's CUDA 13
stack, [Docker Engine](https://docs.docker.com/engine/install/),
[uv](https://docs.astral.sh/uv/getting-started/installation/), `curl`, and the
[NVIDIA Container Toolkit][toolkit]. NVIDIA DGX Spark/GB10 is
supported. The published `latest` image selects the correct architecture automatically;
no separate ARM command is needed.

[toolkit]: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/

Use a GPU with enough free memory for the queued model and enough disk space for its
downloads. Avoid running the worker alongside another GPU workload unless sufficient
memory is available.

### 1. Verify that Docker can use the GPU

Copy and run both commands:

```sh
nvidia-smi
docker run --rm --gpus all ubuntu nvidia-smi
```

Both commands should list your GPU. If the second command fails, finish configuring the
NVIDIA Container Toolkit before continuing.

### 2. Start the worker

Install uv first using its [official installation instructions][uv-install] (for
example, the official standalone installer), then reopen your terminal if needed so
`uv` is on your PATH. uv supplies Python 3.12 and installs the launcher's only
third-party dependency, Click 8.1.8, in an isolated environment; no project installation
is needed.

Run the standalone launcher with one command. No repository clone or saved script is
needed:

```sh
curl -fsSL \
  https://github.com/EuroEval/EuroEval/raw/main/src/scripts/run_volunteer_worker.py |
  uv run --no-project --python 3.12 --with 'click==8.1.8' python -
```

Leave it running: it discovers the public approved release at startup and between jobs,
pulls that exact immutable image, and starts a fresh container for each safe handoff. No
Docker socket is mounted inside the worker. Docker access must already work as your
host user. The launcher uses Click on the host; evaluation and GitHub device sign-in
run inside the image, not in the host Python environment.

[uv-install]: https://docs.astral.sh/uv/getting-started/installation/

Append launcher options after the final `python -`. For example, `python - --once`
finishes at most one evaluation (or exits when idle). `--gpu-health-check` runs the
worker GPU diagnostic once without claiming work. Use
`--gpus 'device=0'` to select a GPU, or `--gpu-memory-utilisation 0.8` to limit offered
GPU memory, or `--context NAME` for another Docker context. Architecture is detected
from Docker; `--architecture arm64` additionally requires an ARM64 Docker host.
`--volume NAME` selects a named cache volume. Keep the default `--launcher-state-dir`
host journal alongside that cache; it contains only image/configuration metadata, not
credentials.

The launcher preserves the image's non-root user, read-only root, capability drop,
no-new-privileges, temporary filesystem, shared memory and persistent cache settings.
Discovery and pull failures retry with visible bounded backoff, then stop without
claiming new work. Repeated update-required responses also stop after bounded retries.
New claims require a worker supporting `runtime_plan_v1`, which registers the evaluation
plan derived from its installed runtime before evaluating. Active older leases can
finish if they report a valid plan; older workers without plan reporting must update
before uploading results or finalising. If an explicitly pinned image receives
`worker_update_required`, select an updated official immutable image and retry.
Ctrl-C forwards cancellation only to the owned container and waits; it never restarts
following cancellation. Re-run the same command later to contribute again.

### 3. Sign in and contribute

The launcher and the manual Docker alternative below run the same worker image. GitHub
sign-in, account permissions and evaluation behavior are the same for both.

On the first run, open the GitHub URL printed in the terminal, enter the short code, and
authorise the shared **EuroEval Volunteer Worker** GitHub App. Complete any GitHub
verification in the browser yourself. No repository or organisation membership is
needed, and the worker never asks you to paste a GitHub token.

The broker can post one `I'd like to evaluate this.` comment under your GitHub account
when needed for issue assignment. It retains your renewable GitHub grant encrypted on
the server; the worker receives only a revocable broker credential.

The worker then evaluates compatible queued work until you press Ctrl-C. If no work is
available, it waits and checks again. To claim at most one evaluation, append `--once`
to the launcher command (or after the image argument for manual Docker).

The named Docker volume preserves authentication, model downloads, and unfinished work
between runs. To contribute again later, run the same launcher command (or manual
`docker run` command); you normally will not need to authenticate again.

Do not add `--privileged`, host networking, the Docker socket, a home-directory mount,
or project credentials. The worker never needs your `HF_TOKEN`, GitHub token, or Upstash
credentials.

### Manual Docker alternative

Manual Docker remains available (update/restart responsibility stays with you):

```sh
docker volume create euroeval-worker-cache

docker run --rm -it \
  --pull=always \
  --name euroeval-worker \
  --gpus all \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  --shm-size=2g \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=512 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -v euroeval-worker-cache:/cache \
  ghcr.io/euroeval/euroeval-worker:latest
```

### Optional: pin the exact image version

For the launcher, use `--image ghcr.io/euroeval/euroeval-worker@sha256:...`. The pin
must be an official immutable manifest-index reference for your architecture; it need
not be the currently promoted release. The pin stays fixed across jobs and does not
require release discovery. Original managed work still resumes before switching images.
The following describes manual Docker pinning:

Pull the current image and note the `sha256:...` value on its `Digest:` line:

```sh
docker pull ghcr.io/euroeval/euroeval-worker:latest
```

Replace `ghcr.io/euroeval/euroeval-worker:latest` in the manual Docker command with
`ghcr.io/euroeval/euroeval-worker@sha256:...`, using that exact digest. Record it for
later runs. Do not select the first entry from an existing image's `RepoDigests`: a
cached image can also have older digest references for the same platform image.

You can also use a specific immutable image reference supplied by a maintainer directly
in the manual Docker command, without pulling `latest` first. This permits validation
of a candidate image before managed release promotion. Use the same documented Docker
settings and sign-in flow above. Without an explicit pin, the launcher discovers the
recommended image between jobs. To update a pinned launcher, change or remove `--image`.

## Direct execution (no Docker)

You can also run the worker straight from a checkout of this repository, without
Docker. This is the only route for Apple Silicon Macs. It can also be used on a Linux
host with an NVIDIA GPU where Docker is unavailable, though that route has not been
verified with these instructions. The worker, its broker protocol and its evaluation
are the same as in the Docker route.

Prerequisites:

- **Apple Silicon Mac**: an arm64 Mac (M1 or newer) on macOS 15 or newer, the Xcode
  Command Line Tools (`xcode-select --install`), and enough free unified memory for the
  queued model. Evaluation runs on the Apple GPU through vLLM's Metal backend. Before
  claiming work, the worker checks that MLX can use the GPU, that vllm-metal's platform
  plugin is installed and not excluded by `VLLM_PLUGINS`, that `VLLM_TARGET_DEVICE` is
  not `cpu`, and that PyTorch can use the GPU (MPS). If any check fails, it stops
  instead of evaluating on the CPU.
- **Linux with an NVIDIA GPU** (expected, not verified): an NVIDIA driver and the
  CUDA Toolkit, with `nvcc` on your `PATH`.
- **Both**: [Node.js](https://nodejs.org/) and pnpm, which `make install` uses for the
  frontend tooling but does not install.

Install once from a clone of this repository:

```sh
git clone https://github.com/EuroEval/EuroEval.git
cd EuroEval
make install
```

`make install` installs Rust and uv if they are missing and sets up Python 3.12 with
every dependency. It also installs the frontend tooling, which takes a few extra minutes,
and asks for a few optional environment variables; press Enter to skip each one, because
the worker needs none of them. On macOS, keep to Python 3.12: the Metal backend is only
published for 3.12, so other Python versions cannot use the Apple GPU.

Then start the worker:

```sh
uv run euroeval-worker
```

The first run signs you in with GitHub exactly as described in [Sign in and
contribute](#3-sign-in-and-contribute). Later runs reuse that sign-in. The worker keeps
running until you stop it with Ctrl-C, and restarting resumes any unfinished lease.

Worker state, the credential and downloaded models live in
`~/.cache/euroeval-worker`. Use `--state-dir` to choose another directory. To remove a
direct-execution worker, stop it, ask the maintainer to revoke its broker credential as
described under [Data and credential handling](#data-and-credential-handling), and then
delete that directory. Deleting the directory alone does not revoke server-side access.

Runs that the Docker launcher does not manage, both direct runs and a manual
`docker run`, are recorded with the image digest `unattested`, because nothing
attests which worker image they use.

## How volunteer evaluation works

1. The worker completes the broker-mediated GitHub App device flow. Any GitHub account
   can participate without repository or organisation membership.
2. It reports NVIDIA hardware and asks for a compatible queued model/language.
3. The broker anonymously verifies that the queued Hugging Face model is public,
   ungated, safetensors-only, free of repository Python
   and remote-code configuration, within the reported disk/GPU limits, and exposes one
   supported EuroEval capability (`encoder` or `generative`).
4. The worker registers its runtime-derived result identities. The broker checks
   canonical coverage, without requiring matching EuroEval versions or matching
   revision metadata for `main` model identities, and the worker evaluates only missing
   identities. Historical results without revision metadata can be reused. Explicit
   non-main revisions use distinct `@revision` model identities in general benchmark
   storage; the public volunteer queue currently selects `main` and does not accept
   pinned requests. The worker independently refetches model metadata and capability,
   then evaluates its assigned datasets with remote code disabled and safetensors
   required.
5. Each record is uploaded idempotently to private Hugging Face staging.
6. For a lease that requires contamination collection, the worker explicitly runs the
   `contamination-detection` task alongside the normal official tasks. Generative models
   reuse the already loaded model for bounded greedy completions; encoder models record
   that the task is not applicable. A lease without that requirement selects only the
   normal official datasets, despite the public default including the canary. The
   resulting canary record uses the ordinary result upload and review path, while its
   broker lease field remains control-plane metadata.
7. The broker validates the complete lease and marks it ready for review.

Public volunteer leases are owned by the authenticated account, the broker's short-lived
lease, and a signed issue marker. The broker reconciles issue assignments for active
workers and submissions awaiting review, preserves manual assignees, and removes its own
assignments when they are no longer needed. GitHub can refuse an assignment; the signed
lease remains authoritative and work can continue.

Accepted signed submissions provide volunteer credit; the repository maintainer is
excluded from volunteer credit but can run a worker. Manual evaluations and older
assignee-backed volunteer leases retain their existing ownership and credit rules.
Removing or replacing a signed marker fences the public lease. The queue shows **Pending
review** after submission and **Awaiting publish** after accepted completion.

A worker can be interrupted safely. The local state and exact result bytes remain in the
named volume. Restarting before lease expiry resumes the same lease; after expiry, the
broker may lease the language again and the old local state is archived. An interrupt
does not immediately release an active lease. Submitted records can be retried without
changing their digest. Completed saved outputs resume upload rather than being
re-evaluated; an incomplete dataset can be rerun.

A `No volunteer evaluation work` message means no compatible, uncovered work is
currently available. `No NVIDIA GPU` means that the host runtime did not expose a usable
GPU. Transient claim failures are retried with backoff. The launcher handles safe update
handoffs automatically. For an HTTP `426` worker update request in manual Docker mode,
pull `latest` again and restart with the same cache volume; do not delete your saved
state.

## Data and credential handling

The `/cache` volume is private worker state. When a lease requires canary collection it
may temporarily contain the private `{row_id, text}` corpus and plaintext-free evidence.
It never contains the scoring key, expected targets, matched controls, Hugging Face
organisation token, or private scoring records. Back it up only if the backup is
protected as a secret, and remove it when decommissioning a worker. To discard a
worker's local credential and cached data:

```sh
docker volume rm euroeval-worker-cache
```

Stop the worker and contact the EuroEval maintainer to revoke its broker credential and
retained GitHub App grant before deleting the volume. Deleting local data alone does not
revoke server-side access. You can also withdraw GitHub App authorisation in your GitHub
settings; ask the maintainer to revoke the broker credential as well.
