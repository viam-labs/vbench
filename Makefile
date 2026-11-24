OMTS_WORKCELL_VERSION ?= 0.1.2

.PHONY: upload-omts-workcell
upload-omts-workcell: omts/workcell.usda omts/cnc-cover.urdf
	rm -f omts-cell.tar.gz
	tar -czf omts-cell.tar.gz -C omts workcell.usda cnc-cover.urdf
	viam packages upload --type archive --org-id $(ORG_ID) --name omts-workcell --version $(OMTS_WORKCELL_VERSION) --path omts-cell.tar.gz

lint:
	uvx ruff check

module.tar.gz: main.py meta.json pyproject.toml run.sh uv.lock
	rm -f $@
	tar czf $@ $^
