"""Canonical HAP heatmap training entry point."""
try:
    from .train_heatmap import main
except ImportError:
    from train_heatmap import main


if __name__ == "__main__":
    main()
