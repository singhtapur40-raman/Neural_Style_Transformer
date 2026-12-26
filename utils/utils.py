from torch.utils.data import Dataset 
import os 
from PIL import Image
from torchvision import transforms


class ImageFolderDataset(Dataset):
    def __init__(self, path, transform = None):
        super().__init__()
        self.path = path   #image folder
        self.transform = transform
        self.files = list(os.listdir(path))  #list of all images names in the folder
        self.files = [pic for pic in self.files if pic.endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.path, self.files[idx])
        img = Image.open(img_path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img 
    

def get_transform(size, crop_img, final_size):

    transform_list = []

    if size > 0:
        transform_list.append(transforms.Resize(size))

    if crop_img:
        transform_list.append(transforms.RandomCrop(final_size))
    else:
        transform_list.append(transforms.Resize(final_size))

    transform_list.append(transforms.ToTensor())

    return transforms.Compose(transform_list)


def adaptive_instance_normalization(c_feats, s_feats):
    #Input -> [batch size, channels, height, width]
    size = c_feats.size()
    c_mean, c_std = calc_mean_std(c_feats)
    s_mean, s_std = calc_mean_std(s_feats)

    normalized_content_features = (c_feats - c_mean.expand(size)) / c_std.expand(size)

    return s_mean.expand(size) * normalized_content_features + s_std.expand(size)


def calc_mean_std(features, eps=1e-5):
    #Input -> [batch size, channels, height, width]
    size = features.size()
    assert (len(size) == 4)
    batch_size, channels = size[:2]

    features_mean = features.view(batch_size, channels, -1).mean(dim=2).view(batch_size, channels, 1, 1) #Reshaping 4d -> 3d
    features_var = features.view(batch_size, channels, -1).var(dim=2, unbiased=False) + eps
    features_std = features_var.sqrt().view(batch_size, channels, 1, 1)

    return features_mean, features_std

