import argparse

def args():
    """Get default arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight_decay', type=float, default=5e-4)




    return parser.parse_args()
