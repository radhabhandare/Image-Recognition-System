import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random

# Create directories
base_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(base_dir, 'data', 'train')

# Classes to generate
classes = ['book', 'bottle', 'glasses', 'notebook', 'pen', 'other_objects']

# Create directories for each class
for class_name in classes:
    class_path = os.path.join(train_dir, class_name)
    os.makedirs(class_path, exist_ok=True)
    print(f"Created directory: {class_path}")

def generate_book_image(index):
    """Generate a synthetic book image"""
    img = Image.new('RGB', (224, 224), color=(random.randint(230, 255), random.randint(230, 255), random.randint(230, 255)))
    draw = ImageDraw.Draw(img)
    
    # Book cover
    cover_color = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
    draw.rectangle([30, 30, 194, 194], fill=cover_color, outline=(0,0,0), width=3)
    
    # Book spine
    draw.rectangle([30, 30, 50, 194], fill=(100,100,100), outline=(0,0,0))
    
    # Pages
    for i in range(5):
        y = 50 + i*30
        draw.line([55, y, 180, y], fill=(255,255,255), width=1)
    
    # Title (simulated with rectangle)
    draw.rectangle([70, 80, 160, 100], fill=(255,255,255), outline=(0,0,0))
    
    return img

def generate_bottle_image(index):
    """Generate a synthetic bottle image"""
    img = Image.new('RGB', (224, 224), color=(random.randint(230, 255), random.randint(230, 255), random.randint(230, 255)))
    draw = ImageDraw.Draw(img)
    
    # Bottle body
    body_color = (random.randint(100, 200), random.randint(100, 200), random.randint(100, 200))
    draw.rectangle([80, 60, 144, 180], fill=body_color, outline=(0,0,0), width=2)
    
    # Bottle neck
    draw.rectangle([100, 30, 124, 60], fill=body_color, outline=(0,0,0), width=2)
    
    # Bottle cap
    cap_color = (random.randint(150, 255), random.randint(150, 255), random.randint(150, 255))
    draw.rectangle([95, 20, 129, 35], fill=cap_color, outline=(0,0,0), width=2)
    
    # Label
    draw.rectangle([85, 90, 139, 130], fill=(255,255,255), outline=(0,0,0))
    
    return img

def generate_glasses_image(index):
    """Generate a synthetic glasses image"""
    img = Image.new('RGB', (224, 224), color=(random.randint(230, 255), random.randint(230, 255), random.randint(230, 255)))
    draw = ImageDraw.Draw(img)
    
    # Left lens
    draw.ellipse([40, 70, 100, 130], outline=(0,0,0), width=3)
    # Right lens
    draw.ellipse([124, 70, 184, 130], outline=(0,0,0), width=3)
    # Bridge
    draw.line([100, 100, 124, 100], fill=(0,0,0), width=3)
    # Temple pieces
    draw.line([40, 100, 20, 120], fill=(0,0,0), width=3)
    draw.line([184, 100, 204, 120], fill=(0,0,0), width=3)
    
    return img

def generate_notebook_image(index):
    """Generate a synthetic notebook image"""
    img = Image.new('RGB', (224, 224), color=(random.randint(230, 255), random.randint(230, 255), random.randint(230, 255)))
    draw = ImageDraw.Draw(img)
    
    # Notebook cover
    cover_color = (random.randint(50, 150), random.randint(50, 150), random.randint(50, 150))
    draw.rectangle([30, 30, 194, 194], fill=cover_color, outline=(0,0,0), width=3)
    
    # Spiral binding
    for i in range(8):
        x = 35 + i*20
        draw.ellipse([x, 35, x+10, 45], outline=(255,255,255), width=2)
    
    # Lines on paper
    for i in range(6):
        y = 60 + i*25
        draw.line([45, y, 180, y], fill=(255,255,255), width=1)
    
    return img

def generate_pen_image(index):
    """Generate a synthetic pen image"""
    img = Image.new('RGB', (224, 224), color=(random.randint(230, 255), random.randint(230, 255), random.randint(230, 255)))
    draw = ImageDraw.Draw(img)
    
    # Pen body
    body_color = (random.randint(0, 100), random.randint(0, 100), random.randint(0, 100))
    draw.rectangle([60, 50, 164, 174], fill=body_color, outline=(0,0,0), width=2)
    
    # Pen tip
    draw.polygon([(60, 50), (112, 30), (164, 50)], fill=(150,150,150), outline=(0,0,0))
    
    # Pen cap
    draw.rectangle([50, 130, 60, 174], fill=(200,200,200), outline=(0,0,0))
    
    # Clip
    draw.line([55, 130, 55, 100], fill=(200,200,200), width=2)
    
    return img

def generate_other_image(index):
    """Generate a random object image"""
    img = Image.new('RGB', (224, 224), color=(random.randint(230, 255), random.randint(230, 255), random.randint(230, 255)))
    draw = ImageDraw.Draw(img)
    
    # Random shapes to simulate various objects
    shape_type = random.choice(['circle', 'square', 'triangle', 'rectangle'])
    
    if shape_type == 'circle':
        # Circle (like a ball)
        x = random.randint(50, 150)
        y = random.randint(50, 150)
        r = random.randint(30, 70)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        draw.ellipse([x-r, y-r, x+r, y+r], fill=color, outline=(0,0,0), width=2)
    
    elif shape_type == 'square':
        # Square (like a box)
        size = random.randint(50, 120)
        x = random.randint(30, 150)
        y = random.randint(30, 150)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        draw.rectangle([x, y, x+size, y+size], fill=color, outline=(0,0,0), width=2)
    
    elif shape_type == 'triangle':
        # Triangle (like a pyramid)
        x = random.randint(50, 150)
        y = random.randint(50, 150)
        size = random.randint(40, 80)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        draw.polygon([(x, y-size), (x-size, y+size), (x+size, y+size)], fill=color, outline=(0,0,0))
    
    else:
        # Rectangle (like a phone)
        w = random.randint(40, 80)
        h = random.randint(80, 120)
        x = random.randint(30, 150)
        y = random.randint(30, 150)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        draw.rectangle([x, y, x+w, y+h], fill=color, outline=(0,0,0), width=2)
        # Screen
        draw.rectangle([x+5, y+5, x+w-5, y+h-10], fill=(200,200,255), outline=(0,0,0))
    
    return img

# Generate 50 images for each class
print("\nGenerating training images...")

# Book images
for i in range(1, 51):
    img = generate_book_image(i)
    img.save(os.path.join(train_dir, 'book', f'book_{i}.png'))
print("Generated 50 book images")

# Bottle images
for i in range(1, 51):
    img = generate_bottle_image(i)
    img.save(os.path.join(train_dir, 'bottle', f'bottle_{i}.png'))
print("Generated 50 bottle images")

# Glasses images
for i in range(1, 51):
    img = generate_glasses_image(i)
    img.save(os.path.join(train_dir, 'glasses', f'glasses_{i}.png'))
print("Generated 50 glasses images")

# Notebook images
for i in range(1, 51):
    img = generate_notebook_image(i)
    img.save(os.path.join(train_dir, 'notebook', f'notebook_{i}.png'))
print("Generated 50 notebook images")

# Pen images
for i in range(1, 51):
    img = generate_pen_image(i)
    img.save(os.path.join(train_dir, 'pen', f'pen_{i}.png'))
print("Generated 50 pen images")

# Other objects images
for i in range(1, 51):
    img = generate_other_image(i)
    img.save(os.path.join(train_dir, 'other_objects', f'other_{i}.png'))
print("Generated 50 other objects images")

print("\n" + "="*50)
print("DATASET CREATION COMPLETE!")
print("="*50)
print(f"Total images generated: 300")
print("\nFolder structure:")
for class_name in classes:
    count = len(os.listdir(os.path.join(train_dir, class_name)))
    print(f"  {class_name}: {count} images")

# Create a verification script without special characters
print("\nCreating verification script...")

with open('verify_dataset.py', 'w', encoding='utf-8') as f:
    f.write('''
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

print(f"\\nTotal images: {total_images}")

# Test data generator
print("\\nTesting data generator...")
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

print("\\n" + "="*50)
print("Dataset is ready for training!")
print("="*50)
print("\\nNext step: Run 'python model/train_model.py'")
''')

print("Verification script created: verify_dataset.py")
print("\nNext steps:")
print("1. Run 'python verify_dataset.py' to check the dataset")
print("2. Run 'python model/train_model.py' to train the model")
print("3. Run 'python app.py' for image upload mode")
print("4. Run 'python camera_app.py' for real-time camera detection")