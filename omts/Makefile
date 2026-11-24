WORKCELL_VERSION ?= 0.1.2

.PHONY: upload-package
upload-package: workcell.usda cnc-cover.urdf
	rm -f package.tar.gz
	tar -czf package.tar.gz $^
	viam packages upload --type archive --org-id $(ORG_ID) --name machine-tending-workcell --version $(WORKCELL_VERSION) --path package.tar.gz

