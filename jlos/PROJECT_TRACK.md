# JL/OS project track

## Goal

Keep the existing boot chain intact and make the ISO boot into a native command line a person can use. Commands must perform real kernel work and show their results. This is a small bare-metal x86 experiment, not a language model yet.

## Working rules

- Preserve the bootloader, kernel entry, interrupt/timer setup, and native HUD that make the ISO boot.
- Build and boot the JL/OS artifact itself. WSL may provide build tools; it is not part of the guest runtime.
- Use the installed system toolchain. Do not create or use a Python virtual environment.
- Display measured work and actual outputs. Do not invent progress bars, scheduler activity, tokens, or model replies.
- Keep changes tied to booting, keyboard interaction, NHIT behavior, or evidence for those things.

## Current checkpoint

- The custom bootloader and kernel reach the native HUD in QEMU.
- PS/2 prompt entry and ENTER were exercised in QEMU. Entering `test` changed the run count, checksum, and NHIT argmax; the HUD shows the argmax as an index, not generated text.
- The made-up microkernel load bars and timing probes were removed from the HUD.
- The old LCG vocabulary picker was removed. Its legacy inference entry point reports `NO_TEXT_MODEL` instead of inventing tokens.
- `make -B ISO=jl-os-experiment-3.iso iso verify` passed from this workspace. The original `jl-os.iso` remains preserved.
- The native shell implements `help`, `status`, `uptime`, `echo`, integer `calc`, `nhit`, and `clear` directly in the kernel HUD.
- QEMU interaction verified `help`, `calc 12 / 4` (result `3`), `echo hi`, unknown-command handling, and `nhit test` (index `57`, checksum `5621`).
- `make -B ISO=jl-os-cli.iso iso verify` passed from this workspace with no compiler warnings. This image contains the shell.
- A visible QEMU session is running `jl-os-cli.iso`; it boots into the shell prompt.
- The embedded NHIT weights' training provenance is not established in this recovered tree.

## Next work, in order

1. Exercise the shell in the visible QEMU session, including backspace, uppercase commands, repeated commands, empty ENTER, and divide-by-zero.
2. Add bounded command history and a readable multi-command output area.
3. Add useful operations only when they map to real kernel features; do not invent file, process, network, or scheduler commands before those features exist.
4. Inspect NHIT's coefficient format and arithmetic, and expose useful numeric output without presenting it as language understanding.
5. Look for recoverable NHIT training/evaluation artifacts and record what can and cannot be established about the embedded weights.
6. Rebuild a separately named ISO after boot-path changes, verify it, and boot the actual artifact in QEMU before calling the change done.

Do not start schedulers, IPC services, or large-model integration until the current interactive NHIT path is solid and the user chooses that direction.
