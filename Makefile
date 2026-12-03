PYTHON ?= python

.PHONY: help test docker-build docker-up docker-down docker-check docker-parity portfolio-demo portfolio-plot

help:
	@printf '%s\n' 'make test             Full offline test suite (no raw datasets)' \
	 'make docker-build     Build serving image (no model data included)' \
	 'make docker-up        Start API with locally built, gitignored bundles' \
	 'make docker-check     Verify live HTTP inference across 3 datasets' \
	 'make docker-parity    Compare Docker vs local inference numerically' \
	 'make portfolio-demo   Capture an actual known-user API call into a GIF' \
	 'make portfolio-plot   Regenerate the final-results figure'

test:
	$(PYTHON) -m pytest tests/ -q

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

docker-check:
	$(PYTHON) -m scripts.verify_docker

docker-parity:
	$(PYTHON) -m scripts.verify_docker_parity

portfolio-demo:
	$(PYTHON) -m scripts.portfolio_demo \
	  --dataset amazon-video-games --model logistic --user-mode known

portfolio-plot:
	$(PYTHON) -m scripts.plot_portfolio_results
