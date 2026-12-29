VERSION ?= 0.1.0
PLATFORM ?= linux/amd64
VIAM ?= viam

SOURCES = \
	main.py \
	rollout.py \
	setup.sh \
	checkpoint-jointpos.manifest \
	checkpoint.manifest \
	meta.json \
	pyproject.toml \
	uv.lock \
	run.sh \
	README.md \
	assets/jaw-map.json

module.tar.gz: $(SOURCES)
	chmod +x run.sh setup.sh
	rm -f $@
	tar czf $@ $(SOURCES)

create-module:
	$(VIAM) module create --name pi05-droid --public-namespace benchmarks || true

publish: module.tar.gz
	$(VIAM) module update --module meta.json
	$(VIAM) module upload --version "$(VERSION)" --platform "$(PLATFORM)" --module meta.json --upload module.tar.gz

clean:
	rm -f module.tar.gz

.PHONY: create-module publish clean
