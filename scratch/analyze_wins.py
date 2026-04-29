import json
from pathlib import Path

meta_path = Path("c:/Users/nikkc/Downloads/MicroGcc/artifacts/registry/v20260429_001233/metadata.json")
with open(meta_path) as f:
    data = json.load(f)

states = data.get("states", {})
winners = {}

for state, info in states.items():
    metrics = info.get("aggregate_metrics", {})
    if not metrics: continue
    # Find model with min rmse
    best_model = min(metrics.keys(), key=lambda m: metrics[m]["rmse"])
    winners[best_model] = winners.get(best_model, 0) + 1

total = sum(winners.values())
print(f"Total states: {total}")
for model, count in winners.items():
    print(f"{model}: {count} wins ({count/total*100:.1f}%)")
