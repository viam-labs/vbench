SOURCES = main.py geometry.py reference.py meta.json pyproject.toml run.sh uv.lock
SCENES = drawer-open-place-close push-t stacking-cups

module.tar.gz: $(SOURCES) prepare.py $(wildcard scenes/*.json)
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	for scene in $(SCENES); do python3 prepare.py "$$scene" "$$tmp/scenes-dist/$$scene" >/dev/null; done; \
	tar --exclude=machine.json -czf "$@" $(SOURCES) -C "$$tmp" scenes-dist

VERSION ?= 0.1.0
PLATFORM ?= linux/amd64
VIAM ?= viam

publish: module.tar.gz
	$(VIAM) module update --module meta.json
	$(VIAM) module upload --version "$(VERSION)" --platform "$(PLATFORM)" --module meta.json --upload module.tar.gz

clean:
	rm -f module.tar.gz

.PHONY: publish clean
