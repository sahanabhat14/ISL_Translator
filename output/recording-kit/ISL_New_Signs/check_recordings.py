"""Count valid examples without importing camera or training libraries."""
from pathlib import Path
from dataset import load_dataset, SIGNS

root = Path(__file__).resolve().parent / "data"
_, labels, _, rejected = load_dataset(root)
selected = ["DRINK", "FOOD", "COME", "GO", "PLAY"]
counts = {sign: int((labels == SIGNS.index(sign)).sum()) for sign in selected}
for sign, count in counts.items():
    print(f"{sign}: {count} valid clips; {max(0, 30-count)} still needed")
for error in rejected:
    print(f"REJECTED: {error}")
print("Ready to transfer." if all(n >= 30 for n in counts.values()) else "Collection is not complete yet.")
