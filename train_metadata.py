"""
Training script for U-Net on METADATA (BUSI) dataset
Same dataset as used in MOFO training for comparison
"""

from model import unet
from data_metadata import get_metadata_generators, load_metadata_dataset
import numpy as np
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from keras.optimizers import Adam
import os

print("=" * 60)
print("U-Net Training on METADATA (BUSI) Dataset")
print("=" * 60)

# Configuration
BATCH_SIZE = 8
EPOCHS = 50
INPUT_SIZE = (256, 256, 1)
LEARNING_RATE = 1e-4

# Create output directory
os.makedirs('output_metadata', exist_ok=True)

print("\nLoading METADATA dataset...")
print("This is the same dataset used for MOFO training")

# Load data
train_images, train_masks, valid_images, valid_masks = load_metadata_dataset(target_size=(256, 256))

print(f"\nDataset loaded:")
print(f"  Training: {len(train_images)} samples")
print(f"  Validation: {len(valid_images)} samples")

# Create model
print("\nCreating U-Net model...")
model = unet(pretrained_weights=None, input_size=INPUT_SIZE)

# Recompile with custom optimizer
model.compile(
    optimizer=Adam(lr=LEARNING_RATE),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(f"\nModel created:")
print(f"  Input size: {INPUT_SIZE}")
print(f"  Learning rate: {LEARNING_RATE}")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Epochs: {EPOCHS}")

# Callbacks
callbacks = [
    ModelCheckpoint(
        'output_metadata/unet_metadata_best.hdf5',
        monitor='val_loss',
        verbose=1,
        save_best_only=True,
        mode='min'
    ),
    ModelCheckpoint(
        'output_metadata/unet_metadata_epoch_{epoch:02d}_acc_{val_accuracy:.4f}.hdf5',
        monitor='val_accuracy',
        verbose=1,
        save_best_only=False,
        period=5  # Save every 5 epochs
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        verbose=1,
        restore_best_weights=True
    )
]

print("\n" + "=" * 60)
print("Starting training...")
print("=" * 60)

# Train model
history = model.fit(
    train_images,
    train_masks,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(valid_images, valid_masks),
    callbacks=callbacks,
    verbose=1
)

print("\n" + "=" * 60)
print("Training completed!")
print("=" * 60)

# Save final model
model.save('output_metadata/unet_metadata_final.hdf5')
print("\nFinal model saved to: output_metadata/unet_metadata_final.hdf5")

# Calculate final metrics
print("\n" + "=" * 60)
print("Final Results:")
print("=" * 60)

train_loss, train_acc = model.evaluate(train_images, train_masks, verbose=0)
valid_loss, valid_acc = model.evaluate(valid_images, valid_masks, verbose=0)

print(f"\nTraining Set:")
print(f"  Loss: {train_loss:.4f}")
print(f"  Accuracy: {train_acc:.4f}")

print(f"\nValidation Set:")
print(f"  Loss: {valid_loss:.4f}")
print(f"  Accuracy: {valid_acc:.4f}")

# Calculate Dice coefficient
def dice_coefficient(y_true, y_pred):
    y_pred_binary = (y_pred > 0.5).astype(np.float32)
    intersection = np.sum(y_true * y_pred_binary)
    return (2. * intersection) / (np.sum(y_true) + np.sum(y_pred_binary) + 1e-7)

print("\nCalculating Dice scores...")
valid_predictions = model.predict(valid_images, verbose=0)
dice_scores = [dice_coefficient(valid_masks[i], valid_predictions[i]) for i in range(len(valid_masks))]
mean_dice = np.mean(dice_scores)
std_dice = np.std(dice_scores)

print(f"\nValidation Dice Score:")
print(f"  Mean: {mean_dice:.4f}")
print(f"  Std: {std_dice:.4f}")

# Save training history
np.save('output_metadata/training_history.npy', history.history)
print("\nTraining history saved to: output_metadata/training_history.npy")

print("\n" + "=" * 60)
print("All done! Model comparison:")
print("=" * 60)
print("\nYou now have two models trained on the same METADATA dataset:")
print("  1. MOFO (PyTorch) - Currently training in MOFO folder")
print("  2. U-Net (Keras) - Just completed here")
print("\nYou can compare their performance!")

