"""Root entry point supporting `python main.py ...` alongside `python -m src.cli ...`."""

from src.cli.app import main

if __name__ == "__main__":
    main()
