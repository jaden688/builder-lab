.DEFAULT_GOAL := help
.PHONY: help jlos-kernel jlos-iso jlos-verify jlos-run jlos-debug \
	jlbuild-iso frankenbuild-iso mpf-full mpf-map

MODEL_PYTHON ?= python3
MODEL_PYTHONPATH := TransformerLens$(if $(PYTHONPATH),:$(PYTHONPATH))
MPF_JSON ?= full_slappy_v1.json
MPF_MAP_JSON ?= slappy_mpf_target.json

help:
	@printf '%s\n' \
	  'Builder Lab commands:' \
	  '  make jlos-kernel       Build the current JL/OS kernel' \
	  '  make jlos-iso          Build the current JL/OS ISO' \
	  '  make jlos-verify       Run the JL/OS artifact verification target' \
	  '  make jlos-run          Run the JL/OS ISO in QEMU' \
	  '  make jlos-debug        Start JL/OS in QEMU with its GDB stub' \
	  '  make jlbuild-iso       Build the earlier JL OS ISO' \
	  '  make frankenbuild-iso  Build the Franken-AO ISO' \
	  '  make mpf-full          Run the full-config MPF attention experiment' \
	  '  make mpf-map           Generate the MPF space mapping report'

jlos-kernel:
	$(MAKE) -C jlos kernel

jlos-iso:
	$(MAKE) -C jlos iso

jlos-verify:
	$(MAKE) -C jlos verify

jlos-run:
	$(MAKE) -C jlos run

jlos-debug:
	$(MAKE) -C jlos debug

jlbuild-iso:
	$(MAKE) -C jlbuild

frankenbuild-iso:
	$(MAKE) -C frankenbuild

mpf-full:
	PYTHONPATH="$(MODEL_PYTHONPATH)" $(MODEL_PYTHON) -u mpf_full_tls.py "$(MPF_JSON)"

mpf-map:
	PYTHONPATH="$(MODEL_PYTHONPATH)" MPF_JSON="$(MPF_MAP_JSON)" $(MODEL_PYTHON) map_mpf_space.py
