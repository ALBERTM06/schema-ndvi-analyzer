# scripts/json_to_toml.py
"""Print a service-account JSON key as a Streamlit secrets TOML block.

Usage:
    python scripts/json_to_toml.py /path/to/schema-sa-key.json

The key stays outside the repo; paste the printed block into Streamlit Cloud > Secrets
(or into .streamlit/secrets.toml for local testing). json.dumps() produces valid TOML strings,
including the escaped newlines in the private key.
"""
import json
import sys


def main(path: str) -> None:
    with open(path, encoding="utf-8") as handle:
        info = json.load(handle)
    print("[gcp_service_account]")
    for key, value in info.items():
        print(f"{key} = {json.dumps(value)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/json_to_toml.py /path/to/key.json")
    main(sys.argv[1])
