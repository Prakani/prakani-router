.PHONY: help shell shell-gpu routerarena-data items estimate

RUN = docker compose run --rm -T
# code folders on the import path (also set in docker-compose.yml); an explicit -e PYTHONPATH must repeat them
SRC = /workspace/lib:/workspace/build:/workspace/callers:/workspace/train:/workspace/router:/workspace/eval
RA_HF = https://huggingface.co/api/datasets/RouteWorks/RouterArena/parquet/default

help:
	@echo "make routerarena-data  RouterArena prompts (parquet), used only for the overlap check -> data/routerarena/"
	@echo "make items             external item set, overlap-checked, train / held-out split   -> data/items.jsonl"
	@echo "make estimate          labelling cost estimate from token counts (no API call)"
	@echo "make shell | shell-gpu Python shell in the cpu / gpu service"

routerarena-data:
	mkdir -p data/routerarena
	for s in full sub_10 robustness; do curl -sfL -o data/routerarena/$$s.parquet $(RA_HF)/$$s/0.parquet; done

items: routerarena-data
	$(RUN) cpu build/build_items.py 2>&1 | grep -v -E "Generating|Downloading|it/s" | tee runs/build_items.log

estimate:
	$(RUN) cpu eval/estimate_cost.py

shell:
	docker compose run --rm cpu

shell-gpu:
	docker compose run --rm gpu
