SOURCES = main.py lite6.py meta.json pyproject.toml run.sh uv.lock
module.tar.gz: $(SOURCES) ../task/rj45.py
	rm -f $@
	tar czf $@ $(SOURCES) -C ../task rj45.py

VERSION ?= 0.1.0
PLATFORM ?= linux/amd64
VIAM ?= viam

publish: module.tar.gz
	$(VIAM) module update --module meta.json
	$(VIAM) module upload --version "$(VERSION)" --platform "$(PLATFORM)" --module meta.json --upload module.tar.gz

clean:
	rm -f module.tar.gz

.PHONY: publish clean
