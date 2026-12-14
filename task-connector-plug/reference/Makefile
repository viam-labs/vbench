SOURCES = main.py lite6.py meta.json pyproject.toml run.sh uv.lock
module.tar.gz: $(SOURCES) ../task/rj45.py
	rm -f $@
	tar czf $@ $(SOURCES) -C ../task rj45.py
