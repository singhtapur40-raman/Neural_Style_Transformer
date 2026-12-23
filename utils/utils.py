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
        img = Image.open(img_path)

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
    
    return transform_list.Compose(transform_list)





