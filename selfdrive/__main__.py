import argparse

from selfdrive.render.app import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m selfdrive")
    parser.add_argument("--agent", metavar="CHECKPOINT",
                        help="watch a trained policy (e.g. runs/NAME/best.zip) fly a hotlap")
    main(parser.parse_args().agent)
