from pathlib import Path
from typing import Tuple, Union
import torch
from PIL import Image
from torch.utils.data import Dataset, random_split, ConcatDataset
from torchvision import transforms, datasets
import medmnist
from medmnist import INFO
from . import runtime

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
train_transform = eval_transform = None
DATASET_LOADERS = {}
DOWNLOAD_PATH = runtime.ROOT / "datasets"
SEED = 42
DATA_ROOT = runtime.ROOT / "datasets" / "custom"


def configure_data(values):
    global train_transform, eval_transform, DOWNLOAD_PATH, SEED, DATA_ROOT, DATASET_LOADERS
    DOWNLOAD_PATH = values["DOWNLOAD_PATH"]
    SEED = values["SEED"]
    DATA_ROOT = values["DATA_ROOT"]
    size = int(runtime.config().get("image_size", IMAGE_SIZE))
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(int(size * 256 / 224)), transforms.CenterCrop(size),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    DATASET_LOADERS = {
        "CIFAR-10": load_cifar, "STL-10": load_stl, "Flowers-102": load_flowers,
        "BloodMNIST": get_medmnist_loader("bloodmnist"),
        "DermaMNIST": get_medmnist_loader("dermamnist"),
        "PneumoniaMNIST": get_medmnist_loader("pneumoniamnist"),
        "Cysts": load_cysts, "Eggs": load_eggs, "Random": load_random,
    }


def create_dataset_splits(
    dataset: Dataset, 
    val_split: float = 0.1, 
    test_split: float = 0.1,
    seed: int = 42
) -> Union[Tuple[Dataset, Dataset], Tuple[Dataset, Dataset, Dataset]]:
    """
    Divide um dataset genérico do PyTorch/Torchvision e retorna os DataLoaders.

    Args:
        dataset: Objeto Dataset do PyTorch.
        val_split: Proporção de dados para validação (0.0 a 1.0). Se 0, não cria validação.
        test_split: Proporção de dados para teste (0.0 a 1.0).
        batch_size: Tamanho do lote.
        num_workers: Threads para carregamento de dados.
        seed: Semente para garantir reprodutibilidade no split.

    Returns:
        (train_loader, test_loader) se val_split == 0.0
        (train_loader, val_loader, test_loader) caso contrário.
    """
    total_size = len(dataset)

    test_size = int(total_size * test_split)
    val_size = int(total_size * val_split)

    train_size = total_size - val_size - test_size

    generator = torch.Generator().manual_seed(seed)

    if val_size > 0:
        train_ds, val_ds, test_ds = random_split(
            dataset, [train_size, val_size, test_size], generator=generator
        )
        return train_ds, val_ds, test_ds
    else:
        train_ds, test_ds = random_split(
            dataset, [train_size, test_size], generator=generator
        )
        return train_ds, test_ds


def load_cifar(val_ratio=0.2,
               test_ratio=0.2):
    train = datasets.CIFAR10(root=DOWNLOAD_PATH, train=True, download=True, transform=eval_transform)
    test = datasets.CIFAR10(root=DOWNLOAD_PATH, train=False, download=True, transform=eval_transform)
    full = ConcatDataset([train, test])
    splits = create_dataset_splits(full, val_split=val_ratio, test_split=test_ratio, seed=SEED)

    if len(splits) == 3:
        train_ds, val_ds, test_ds = splits
    else:
        train_ds, test_ds = splits
        val_ds = None

    classes = train.classes
    n_classes = len(classes)

    return train_ds, val_ds, test_ds, n_classes


def load_stl(val_ratio=0.2,
            test_ratio=0.2):
    train = datasets.STL10(root=DOWNLOAD_PATH, split='train', download=True, transform=eval_transform)
    test = datasets.STL10(root=DOWNLOAD_PATH, split='test', download=True, transform=eval_transform)
    full = ConcatDataset([train, test])
    splits = create_dataset_splits(full, val_split=val_ratio, test_split=test_ratio, seed=SEED)

    if len(splits) == 3:
        train_ds, val_ds, test_ds = splits
    else:
        train_ds, test_ds = splits
        val_ds = None

    classes = train.classes
    n_classes = len(classes)

    return train_ds, val_ds, test_ds, n_classes


def load_flowers():
    train = datasets.Flowers102(root=DOWNLOAD_PATH, split='train', download=True, transform=eval_transform)
    val = datasets.Flowers102(root=DOWNLOAD_PATH, split='val', download=True, transform=eval_transform)
    test = datasets.Flowers102(root=DOWNLOAD_PATH, split='test', download=True, transform=eval_transform)

    classes = train.classes
    n_classes = len(classes)

    return train, val, test, n_classes


def get_medmnist_loader(dataset_name, transform=None, download_path=None):
    """Retorna uma FUNÇÃO (ponteiro) sem parâmetros com a assinatura padronizada."""
    transform = transform or eval_transform
    download_path = download_path or DOWNLOAD_PATH
    info = INFO[dataset_name]
    dataset_cls = getattr(medmnist, info['python_class'])

    extra_args = {}
    if info['n_channels'] == 1:
        extra_args['as_rgb'] = True

    def loader():
        train = dataset_cls(root=download_path, split='train', download=True, transform=transform, **extra_args)
        val = dataset_cls(root=download_path, split='val', download=True, transform=transform, **extra_args)
        test = dataset_cls(root=download_path, split='test', download=True, transform=transform, **extra_args)

        n_classes = len(info['label'])
        return train, val, test, n_classes

    return loader


class ImageDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Dataset split directory was not found: {image_dir}")

        # Custom datasets may contain JPEGs as well as PNGs. Keep discovery
        # case-insensitive so an otherwise valid split does not appear empty.
        supported_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        self.image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported_extensions
        )
        if not self.image_paths:
            raise ValueError(
                f"No supported images found in dataset split: {image_dir} "
                f"(supported: {', '.join(sorted(supported_extensions))})"
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = int(img_path.name.split("_")[0])
        if self.transform:
            image = self.transform(image)
        return image, label-1


def load_cysts():
    images_path = DATA_ROOT / "intestinal-parasites-datasets" / "protozoan-cysts" / "images-split"
    train = ImageDataset(images_path / "train", transform=eval_transform)
    val = ImageDataset(images_path / "validation", transform=eval_transform)
    test = ImageDataset(images_path / "test", transform=eval_transform)

    n_classes = 7

    return train, val, test, n_classes


def load_eggs():
    images_path = DATA_ROOT / "intestinal-parasites-datasets" / "helminth-eggs" / "images-split"
    train = ImageDataset(images_path / "train", transform=eval_transform)
    val = ImageDataset(images_path / "validation", transform=eval_transform)
    test = ImageDataset(images_path / "test", transform=eval_transform)

    n_classes = 9

    return train, val, test, n_classes


def load_random():
    # Create a random dataset with 1000 samples, 3 channels, and 224x224 images
    class RandomDataset(Dataset):
        def __init__(self, num_samples=10000, num_classes=10, transform=None):
            self.num_samples = num_samples
            self.num_classes = num_classes
            self.transform = transform

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            # Generate a random image and a random label
            image = torch.rand(3, 224, 224)  # Random image with 3 channels
            # make it IMage obj type
            image = transforms.ToPILImage()(image)
            label = torch.randint(0, self.num_classes, (1,)).item()  # Random label
            if self.transform:
                image = self.transform(image)
            return image, label

    return RandomDataset(6000, 10, eval_transform), RandomDataset(2000, 10, eval_transform), RandomDataset(2000, 10, eval_transform), 10

