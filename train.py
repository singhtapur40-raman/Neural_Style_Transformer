import argparse 
import torch 
from torch.utils.data import DataLoader
from pathlib import Path
from utils.utils import *
from utils.models import *
import torch.optim as optim
from tqdm import tqdm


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
    parser.add_argument('--epochs', type=int, default=1, help='Epochs for training loop')
    parser.add_argument('--c_weight', type=float, default=1.0, help='Weight for Content Loss')
    parser.add_argument('--s_weight', type=float, default=10.0, help='Weight for Style Loss')
    parser.add_argument('--log_interval', type=int, default=1, help='Log interval in Epoch training')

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

    mse_loss = torch.nn.MSELoss()

    encoder.eval()

    running_loss = None 
    running_closs = None
    running_sloss = None

    for epoch in range(args.epochs):

        progress_bar = tqdm(zip(content_dataloader, style_dataloader), 
                            total=min(len(content_dataloader), len(style_dataloader)))
        
        running_loss = 0
        running_closs = 0
        running_sloss = 0
        
        for content_batch , style_batch in progress_bar:

            content_batch = content_batch.to(device)
            style_batch = style_batch.to(device)

            #Passing the batches of images through the encoder to get the fetaures
            c_features = encoder(content_batch)
            s_features = encoder(style_batch)

            #Need only last output from encoder for AdaIN 
            t = adaptive_instance_normalization(c_features[-1], s_features[-1])

            # print('Type :', type(t))
            # print('Shape :', t.shape)

            #Generated Image as Output
            g = decoder(t)

            g_features = encoder(g)

            c_loss = mse_loss(g_features[-1], t) * args.c_weight

            s_loss = 0
            for g_f, s_f in zip(g_features, s_features):
                g_mean, g_std = calc_mean_std(g_f)
                s_mean, s_std = calc_mean_std(s_f)
                s_loss += mse_loss(g_mean, s_mean) + mse_loss(g_std, s_std)

            s_loss = s_loss * args.s_weight

            loss = c_loss + s_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            progress_bar.set_description(f'Loss:{loss.item():4f}, Content-Loss:{c_loss.item():4f}, Style-Loss:{s_loss.item():4f}')

            running_loss += loss.item()
            running_closs += c_loss.item()
            running_sloss += s_loss.item()

        scheduler.step()

        num_batches = min(len(content_dataloader), len(style_dataloader))

        running_loss /= num_batches
        running_closs /= num_batches
        running_sloss /= num_batches

        if (epoch+1) % args.log_interval == 0:
            tqdm.write(f'EPOCH {epoch+1} ->  Overall-loss:{running_loss:4f}, Content-loss:{running_closs:4f}, Style-loss:{running_sloss:4f}')

        

if __name__ == '__main__':
    main()
