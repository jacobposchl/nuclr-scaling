"""Compare Newton logistic regression against LDA on the existing VB embeddings."""
import argparse
from src.artifacts.newton_epoch_decoding import analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collections',required=True)
    parser.add_argument('--baseline',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use between 1 and 8 CPU workers')
    analyze(args.collections,args.baseline,args.output,args.workers)


if __name__=='__main__':
    main()
