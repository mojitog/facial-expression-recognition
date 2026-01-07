from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch

TRAIN_DATASET_PATH = 'data/1/train'
TEST_DATASET_PATH = 'data/1/test'

BATCH_SIZE = 64
IMG_SIZE = 224
NUM_WORKERS = 0
VAL_SPLIT = 0.1

def build_dataloaders():
    
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])

    full_train_dataset = datasets.ImageFolder(TRAIN_DATASET_PATH, transform=train_transforms)
    test_dataset = datasets.ImageFolder(TEST_DATASET_PATH, transform=test_transforms)

    val_size = int(VAL_SPLIT * len(full_train_dataset))
    train_size = len(full_train_dataset) - val_size
    val_dataset, train_dataset = random_split(full_train_dataset, [val_size, train_size])

    val_dataset.dataset.transform = test_transforms

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    class_names = full_train_dataset.classes
    num_classes = len(class_names)

    return train_loader, val_loader, test_loader, num_classes, class_names

train_loader, val_loader, test_loader, num_classes, class_names = build_dataloaders()

print(f'Class names: {class_names}')

#images, labels = next(iter(train_loader))
#print(f"Batch image tensor shape: {images.shape}")
#print(f"Batch label tensor shape: {labels.shape}")
#print(f"Unique labels in batch: {torch.unique(labels)}")

#print(f"Test dataset: {test_loader}")