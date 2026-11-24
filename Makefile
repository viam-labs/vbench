OMTS_WORKCELL_VERSION ?= 0.1.1

.PHONY: upload-omts-workcell
upload-omts-workcell: omts/workcell.usda
	rm -f omts-cell.tar.gz
	tar -czf omts-cell.tar.gz -C omts workcell.usda
	viam packages upload --type archive --org-id $(ORG_ID) --name omts-workcell --version $(OMTS_WORKCELL_VERSION) --path omts-cell.tar.gz
