install:
	@pip install -e .

clean:
	@rm -f */version.txt
	@rm -f .coverage
	@rm -rf */.ipynb_checkpoints
	@rm -Rf build
	@rm -Rf */__pycache__
	@rm -Rf */*.pyc
	@echo "🧽 Cleaned up successfully!"

all: install clean

data:
	@python carecast/ml_functions/preprocess.py

spine:
	@python carecast/ml_functions/build_ts.py

test:
	@pytest -v tests

# Specify package name
lint:
	@black package/
