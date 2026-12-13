"""Fit and plot the requested retained cell-type decoders across VB epochs."""
import argparse
from src.artifacts.cell_decoder_retention import analyze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collections',required=True)
    parser.add_argument('--reference',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--epochs',type=int,nargs='+',default=[5,10,20,30,40,50])
    args=parser.parse_args()
    if args.epochs != sorted(set(args.epochs)):
        parser.error('Epochs must be unique and increasing')
    analyze(args.collections,args.reference,args.output,args.epochs)


if __name__=='__main__':
    main()
