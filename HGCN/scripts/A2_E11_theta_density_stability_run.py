"""Initialize float64 before E11 preprocessing and resume checks."""
import torch


def main():
    torch.set_default_dtype(torch.float64)
    from A2_E11_theta_density_stability import main as run
    run()


if __name__ == "__main__":
    main()
