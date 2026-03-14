.PHONY: install kernel notebook clean

install:
	uv sync

kernel:
	uv run python -m ipykernel install --user --name metaheuristics --display-name "Python (metaheuristics)"

notebook:
	uv run jupyter notebook notebooks/main.ipynb

clean:
	rm -rf logs/*.csv logs/convergence/*.csv
