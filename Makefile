VERSION ?= 0.1.0
PLATFORM ?= linux/amd64

MODULE_DIRS = \
	experiments/pi05-droid \
	task-manipulation \
	task-clutter-pick/task \
	task-clutter-pick/reference \
	task-connector-plug/task \
	task-connector-plug/reference

lint:
	uvx ruff check

test:
	python3 -m unittest discover -s experiments/pi05-droid -p 'test_*.py'
	npm --prefix site test

build-modules:
	@for dir in $(MODULE_DIRS); do $(MAKE) -C "$$dir" module.tar.gz; done

publish-pi05-droid:
	$(MAKE) -C experiments/pi05-droid publish VERSION="$(VERSION)" PLATFORM="$(PLATFORM)"

publish-modules:
	@for dir in $(MODULE_DIRS); do $(MAKE) -C "$$dir" publish VERSION="$(VERSION)" PLATFORM="$(PLATFORM)"; done

.PHONY: lint test build-modules publish-pi05-droid publish-modules
