
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("="*50)
print("VERIFYING DATASET")
print("="*50)

train_dir = 'data/train'

# Count images
total_images = 0
for class_name in os.listdir(train_dir):
    class_path = os.path.join(train_dir, class_name)
    if os.path.isdir(class_path):
        images = [f for f in os.listdir(class_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
        count = len(images)
        total_images += count
        print(f"{class_name}: {count} images")

print(f"\nTotal images: {total_images}")

# Test data generator
print("\nTesting data generator...")
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

try:
    generator = datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )
    print(f"SUCCESS! Found {generator.samples} training images")
    print(f"Classes: {generator.class_indices}")
    
    # Test validation generator
    val_generator = datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )
    print(f"SUCCESS! Found {val_generator.samples} validation images")
    
except Exception as e:
    print(f"ERROR: {e}")

print("\n" + "="*50)
print("Dataset is ready for training!")
print("="*50)
print("\nNext step: Run 'python model/train_model.py'")
