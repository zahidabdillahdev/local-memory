.PHONY: test test-unittest test-pytest lint build clean

test: lint test-unittest test-pytest

test-unittest:
	python -m unittest discover -s tests

test-pytest:
	cd tests && python -m pytest -c pytest.ini

lint:
	python -m ruff check .

build:
	python -m build

clean:
	rm -rf build dist *.egg-info
