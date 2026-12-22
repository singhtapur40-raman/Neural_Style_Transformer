import argparse 
from sympy import arg
import torch 
from pathlib import Path

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--content_dir', type=str, default='/Users/tapursingh/Desktop/major projects/Neural_Style_Transformer/content_data',
                        help='Location of Content Images')
    parser.add_argument('--style_dir', type=str, default='/Users/tapursingh/Desktop/major projects/Neural_Style_Transformer/style_data',
                        help='Location of Style Images')
    parser.add_argument('--vgg', type=str, default='/Users/tapursingh/Desktop/major projects/Neural_Style_Transformer/vgg_normalised.pth',
                        help='Location of pre-trained VGG model')
    parser.add_argument('--experiment', type=str, default='experiment1', help='Name of experiment')

    return parser.parse_args()

def main():
    args = parse_arguments()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 

    save_dir = Path('experiments')/args.experiment
    save_dir.mkdir(parents=True, exist_ok=True)

    #Save Arguments Values
    with open(save_dir/'args.txt', 'w') as args_file:
        for key, value in vars(args).items():
            args_file.write(f'{key}: {value}\n')
    





if __name__ == '__main__':
    main()
