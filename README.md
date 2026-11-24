# Builder Lab

Builder Lab is the recovered workspace for JL/OS kernel work and Qwen/MPF model experiments. It gives those related experiments one home and one command entry point while keeping their build and runtime boundaries explicit.

## Areas

| Area | Location | Purpose |
|---|---|---|
| JL/OS current kernel | [`jlos/`](jlos/) | Multiboot bare-metal kernel, ISO build, serial boot path, and verification guide |
| Earlier kernel builds | [`jlbuild/`](jlbuild/) and [`frankenbuild/`](frankenbuild/) | Earlier JL/OS and Franken-AO kernel variants |
| MPF experiments | Root `*.py`, `*.json`, and `*.log` files | Qwen3.5-4B persona, attention, and persistence experiments |
| TransformerLens source | [`TransformerLens/`](TransformerLens/) | Local model library source and Python environment used by the experiments |

The model experiments run in Linux/WSL with Python, PyTorch, and Hugging Face model files. JL/OS builds as a freestanding 32-bit x86 kernel and runs under QEMU or suitable hardware. They share experiment history and workspace tooling; they are not one executable or runtime.

## Start here

Run commands from this directory in WSL/Linux:

```sh
make help
make jlos-verify
```

The current kernel's boot chain, toolchain requirements, and verification evidence are described in [`jlos/BAREMETAL_BOOT_GUIDE.md`](jlos/BAREMETAL_BOOT_GUIDE.md). Use the root Makefile to dispatch builds and experiments without changing into component directories.

## Model experiments

The saved Qwen/MPF artifacts are research inputs and partial results, not a packaged model or a validated product. Model commands use the system `python3` interpreter and the checked-in TransformerLens source. The system interpreter must already have the required packages and Hugging Face model files.

```sh
make mpf-full MPF_JSON=full_slappy_v1.json
make mpf-map
```

The default MPF runner uses the active WSL system `python3`. Override `MODEL_PYTHON` to select another installed system interpreter. `MPF_JSON` selects the persona/configuration file for the full-config run. No virtual environment is created or activated by these commands. The recovered machine currently lacks PyTorch in its system interpreters, so model execution needs the required packages installed into the chosen system Python before it can run.

For the mapping run, `MPF_MAP_JSON` selects its input file; the default is `slappy_mpf_target.json`.

## Recovery notes

- This snapshot contains no Git history, so original revisions and local diffs cannot be recovered from it.
- `TransformerLens/.env` is private configuration and must stay untracked. Create or restore it locally when needed.
- `.local/`, `.config/`, `.nv/`, the recovered legacy `.venv`, and generated build outputs are machine state or rebuildable artifacts, not project source. The project commands do not use the legacy environment.
- Some older scripts still contain paths from the original `/home/builder` layout. Prefer the root Makefile entry points; update an individual legacy script before relying on it from a different layout.
- Existing logs are historical evidence. A build artifact or source comment is not by itself proof that a current build, ISO verification, or multi-turn experiment passed.
