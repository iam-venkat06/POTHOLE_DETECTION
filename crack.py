import os
import cv2
import torch
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# Input & Output Paths
input_dir = r"C:\Users\tharmarajt\Desktop\cracks\cracks\images"
output_dir = r"C:\Users\tharmarajt\Desktop\output_crack"

# Albumentations pipeline
albumentations_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.Rotate(limit=25, p=0.5),
    A.GaussianBlur(p=0.3),
    ToTensorV2()
])

# RandAugment (Torchvision)
rand_augment = T.RandAugment(num_ops=2, magnitude=9)

# Make sure output folder exists
os.makedirs(output_dir, exist_ok=True)

# Loop through all images directly inside input_dir
for img_name in os.listdir(input_dir):
    img_path = os.path.join(input_dir, img_name)

    # Check to ensure it is a file and likely an image
    if os.path.isfile(img_path):
        # Read image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Couldn't read {img_path}, skipping.")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Albumentations transform
        aug_img = albumentations_transform(image=image)["image"]
        aug_img = aug_img.permute(1, 2, 0).numpy()

        # Convert to PIL for RandAugment
        pil_img = Image.fromarray(aug_img)
        rand_aug_img = rand_augment(pil_img)

        # Save augmented image
        save_file = os.path.join(output_dir, f"aug_{img_name}")
        rand_aug_img.save(save_file)

print("✅ Data augmentation done! Augmented images saved in:", output_dir)
