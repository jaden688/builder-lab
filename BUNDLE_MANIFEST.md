# Builder Lab bundle manifest

This Desktop folder is a complete source snapshot of the recovered Builder Lab workspace, with the current JL/OS shell changes and built OS artifacts included.

## Included

- All 118 files tracked in the source workspace at bundle time.
- Current JL/OS source edits and jlos/PROJECT_TRACK.md.
- All .iso, .bin, .flat, and .o build artifacts found under jlos/, jlbuild/, and rankenbuild/ (30 artifacts).
- The current interactive shell ISO: jlos/jl-os-cli.iso.

## Local baseline

This folder has a fresh Git history so the source machine's local author email is not copied into the private repository. The source workspace is unchanged.

## Kept out

Private or machine-specific state is not project source and is not included: .env credentials, .venv, .config, .local, .nv, .landscape, session_history.json, local Git/Claude settings, Python caches, and the source workspace's .git directory. A known-pattern credential scan of the tracked project files found no matches.

## Build and boot

From WSL, run cd jlos && make -B ISO=jl-os-cli.iso iso verify. The resulting ISO boots the freestanding kernel and native command shell. Run qemu-system-i386 -cdrom jlos/jl-os-cli.iso -m 256M to interact with it.
