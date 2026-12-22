import csv
from pathlib import Path
from experiments.run_e1 import run_experiment


def run_from_file(config_path="experiments.txt", output_csv="results_e1.csv"):
    results = []
    lines = Path(config_path).read_text().splitlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        dataset_id, model, attack, poison_rate, seed = [x.strip() for x in line.split(",")]
        res, _ = run_experiment(
            dataset_id=int(dataset_id),
            model_name=model,
            poison_rate=float(poison_rate),
            attack=attack,
            seed=int(seed),
        )
        results.append(res)

    if results:
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved {len(results)} runs to {output_csv}")


if __name__ == "__main__":
    run_from_file()