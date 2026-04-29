import json
import os
from pathlib import Path

def print_summary():
    registry_dir = Path("artifacts/registry")
    manifest_path = registry_dir / "manifest.json"
    
    if not manifest_path.exists():
        print("No models have been fully trained yet.")
        return

    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    
    current_version = manifest.get("current")
    if not current_version:
        print("Manifest missing current version.")
        return

    metadata_path = registry_dir / current_version / "metadata.json"
    if not metadata_path.exists():
        print(f"Metadata not found for version {current_version}.")
        return

    with open(metadata_path, "r") as f:
        meta = json.load(f)

    states = meta.get("states", {})
    if not states:
        print("No state results found.")
        return

    print(f"\n{'='*80}")
    print(f"FORECASTING RESULTS SUMMARY (Version: {current_version})")
    print(f"{'='*80}")
    print(f"{'State':<20} | {'Winning Models':<25} | {'Lowest RMSE':<15} | {'Lowest MAE':<15}")
    print("-" * 80)

    for state, data in sorted(states.items()):
        if data.get("error"):
            print(f"{state:<20} | {'FAILED: ' + data['error']:<59}")
            continue
        
        selected = ", ".join(data.get("selected_models", []))
        
        # Find the absolute lowest RMSE across all models evaluated for this state
        metrics = data.get("aggregate_metrics", {})
        min_rmse = min((m["rmse"] for m in metrics.values() if "rmse" in m), default=0)
        min_mae = min((m["mae"] for m in metrics.values() if "mae" in m), default=0)
        
        # Format large numbers nicely (e.g. 1.2M)
        rmse_fmt = f"{min_rmse/1e6:.2f}M" if min_rmse > 0 else "N/A"
        mae_fmt = f"{min_mae/1e6:.2f}M" if min_mae > 0 else "N/A"

        print(f"{state:<20} | {selected:<25} | {rmse_fmt:<15} | {mae_fmt:<15}")

    print(f"{'='*80}\n")
    print(f"Total states processed: {len(states)}\n")

if __name__ == "__main__":
    print_summary()
