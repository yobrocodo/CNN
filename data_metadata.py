"""
Data loader for METADATA (BUSI) dataset for U-Net training
Adapted to work with the same dataset used in MOFO training
"""

import numpy as np
import os
from PIL import Image
from keras.preprocessing.image import ImageDataGenerator
import skimage.transform as trans

def load_metadata_dataset(base_path='../MOFO/Multi-Organ Database/Dataset_METADATA', target_size=(256, 256)):
    """
    Load METADATA dataset from the MOFO project folder
    
    Args:
        base_path: Path to Dataset_METADATA folder
        target_size: Size to resize images to (256, 256) for U-Net
    
    Returns:
        train_images, train_masks, valid_images, valid_masks
    """
    
    def load_images_from_folder(img_folder, mask_folder):
        images = []
        masks = []
        
        img_files = sorted(os.listdir(img_folder))
        
        for img_file in img_files:
            # Load image
            img_path = os.path.join(img_folder, img_file)
            img = Image.open(img_path).convert('L')  # Convert to grayscale
            img = img.resize(target_size)
            img = np.array(img) / 255.0  # Normalize to [0, 1]
            
            # Load mask
            mask_path = os.path.join(mask_folder, img_file)
            mask = Image.open(mask_path).convert('L')
            mask = mask.resize(target_size)
            mask = np.array(mask) / 255.0
            mask = (mask > 0.5).astype(np.float32)  # Binarize
            
            images.append(img)
            masks.append(mask)
        
        return np.array(images), np.array(masks)
    
    # Load training data
    train_img_folder = os.path.join(base_path, 'Train', 'USImage')
    train_mask_folder = os.path.join(base_path, 'Train', 'Mask')
    train_images, train_masks = load_images_from_folder(train_img_folder, train_mask_folder)
    
    # Load validation data
    valid_img_folder = os.path.join(base_path, 'Valid', 'USImage')
    valid_mask_folder = os.path.join(base_path, 'Valid', 'Mask')
    valid_images, valid_masks = load_images_from_folder(valid_img_folder, valid_mask_folder)
    
    # Reshape to add channel dimension (samples, height, width, channels)
    train_images = train_images.reshape((-1, target_size[0], target_size[1], 1))
    train_masks = train_masks.reshape((-1, target_size[0], target_size[1], 1))
    valid_images = valid_images.reshape((-1, target_size[0], target_size[1], 1))
    valid_masks = valid_masks.reshape((-1, target_size[0], target_size[1], 1))
    
    print(f"Loaded training data: {train_images.shape[0]} samples")
    print(f"Loaded validation data: {valid_images.shape[0]} samples")
    
    return train_images, train_masks, valid_images, valid_masks


def create_data_generator(augmentation=True):
    """
    Create ImageDataGenerator for data augmentation
    
    Args:
        augmentation: Whether to apply data augmentation
    
    Returns:
        ImageDataGenerator object
    """
    if augmentation:
        data_gen_args = dict(
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
    else:
        data_gen_args = dict()
    
    return ImageDataGenerator(**data_gen_args)


def get_metadata_generators(batch_size=8, target_size=(256, 256)):
    """
    Get data generators for training and validation
    
    Args:
        batch_size: Batch size for training
        target_size: Image size
    
    Returns:
        train_generator, validation_generator, train_steps, valid_steps
    """
    # Load data
    train_images, train_masks, valid_images, valid_masks = load_metadata_dataset(target_size=target_size)
    
    # Create generators
    image_datagen = create_data_generator(augmentation=True)
    mask_datagen = create_data_generator(augmentation=True)
    
    # Seed for synchronized augmentation
    seed = 42
    
    # Training generator
    image_generator = image_datagen.flow(
        train_images,
        batch_size=batch_size,
        seed=seed
    )
    
    mask_generator = mask_datagen.flow(
        train_masks,
        batch_size=batch_size,
        seed=seed
    )
    
    train_generator = zip(image_generator, mask_generator)
    
    # Validation data (no augmentation)
    valid_datagen = ImageDataGenerator()
    valid_generator = valid_datagen.flow(
        valid_images,
        valid_masks,
        batch_size=batch_size
    )
    
    train_steps = len(train_images) // batch_size
    valid_steps = len(valid_images) // batch_size
    
    return train_generator, valid_generator, train_steps, valid_steps, (train_images, train_masks, valid_images, valid_masks)

