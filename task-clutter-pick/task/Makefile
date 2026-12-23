module.tar.gz: main.py meta.json pyproject.toml run.sh uv.lock
	rm -f $@
	tar czf $@ $^

VERSION ?= 0.1.0
PLATFORM ?= linux/amd64
VIAM ?= viam

publish: module.tar.gz
	$(VIAM) module update --module meta.json
	$(VIAM) module upload --version "$(VERSION)" --platform "$(PLATFORM)" --module meta.json --upload module.tar.gz

clean:
	rm -f module.tar.gz

.PHONY: publish clean
