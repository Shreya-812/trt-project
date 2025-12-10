import json
import os

def load_json(path: str):
    """
    Loads JSON config (e.g., export settings, test cases).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON config not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def save_json(data, path: str):
    """
    Saves Python dict → JSON (pretty format).
    """
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def print_section(title: str):
    """
    Pretty formatting for console sections.
    """
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
