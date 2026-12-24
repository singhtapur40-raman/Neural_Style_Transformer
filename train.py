import argparse 
import torch 
from torch.utils.data import DataLoader
from pathlib import Path
from utils.utils import *
from utils.models import *
import torch.optim as optim

def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument('--content_dir', type=str, default='/Users/tapursingh/Desktop/major projects/Neural_Style_Transformer/content_data',
                        help='Location of Content Images')
    parser.add_argument('--style_dir', type=str, default='/Users/tapursingh/Desktop/major projects/Neural_Style_Transformer/style_data',
                        help='Location of Style Images')
    parser.add_argument('--vgg', type=str, default='/Users/tapursingh/Desktop/major projects/Neural_Style_Transformer/vgg_normalised.pth',
                        help='Location of pre-trained VGG model')
    parser.add_argument('--experiment', type=str, default='experiment1', help='Name of experiment')
    parser.add_argument('--final_size', type=int, default=256, help='Final size of the image')
    parser.add_argument('--content_size', type=int, default=512, help='Size of the content image')
    parser.add_argument('--style_size', type=int , default=512, help='Size of the style image')
    parser.add_argument('--crop_image', action='store_true', default=True, help='Whether to crop the image or not')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for the dataloader')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate for the optimizer')
    parser.add_argument('--lr_decay', type=float, default=5e-5, help='Learning rate decay')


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

    content_transform = get_transform(args.content_size, args.crop_image, args.final_size)
    content_dataset = ImageFolderDataset(args.content_dir, content_transform)

    style_transform = get_transform(args.style_size, args.crop_image, args.final_size)
    style_dataset = ImageFolderDataset(args.style_dir, style_transform)

    content_dataloader = DataLoader(content_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, drop_last=True)
    style_dataloader = DataLoader(style_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, drop_last=True)

    print('Number of batches in content dataset :', len(content_dataloader))
    print('Number of batches in style dataset :', len(style_dataloader))

    encoder = VGGEncoder(args.vgg).to(device)
    decoder = Decoder().to(device)

    optimizer = optim.Adam(decoder.parameters(), lr=args.lr)

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 / (1.0 + args.lr_decay * epoch))









if __name__ == '__main__':
    main()
