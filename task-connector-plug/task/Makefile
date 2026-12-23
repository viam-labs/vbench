SOURCES = main.py rj45.py meta.json pyproject.toml run.sh uv.lock

module.tar.gz: $(SOURCES) ../prepare.py ../assets/fragment.json
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	uv run --no-project --with usd-core python ../prepare.py "$$tmp/scenes-dist" \
	  --isaac-exe /bin/true --obstacle-exe /bin/true --remote-assets >/dev/null; \
	tar -czf "$@" $(SOURCES) -C "$$tmp" scenes-dist/workcell.usda scenes-dist/bench_socket.usda scenes-dist/bench_plug.usda

VERSION ?= 0.1.0
PLATFORM ?= linux/amd64
VIAM ?= viam

publish: module.tar.gz
	$(VIAM) module update --module meta.json
	$(VIAM) module upload --version "$(VERSION)" --platform "$(PLATFORM)" --module meta.json --upload module.tar.gz

clean:
	rm -f module.tar.gz

.PHONY: publish clean
