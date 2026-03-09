import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import cv2

# Set paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_dir = os.path.join(base_dir, 'data', 'train')
test_dir = os.path.join(base_dir, 'data', 'test')
model_save_path = os.path.join(base_dir, 'model', 'image_classifier_model.keras')
labels_save_path = os.path.join(base_dir, 'model', 'class_labels.txt')

# Parameters
img_height, img_width = 224, 224
batch_size = 32
epochs = 20

def create_data_generators():
    """Create data generators with augmentation for training"""
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )
    
    # Only rescaling for validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    validation_generator = val_datagen.flow_from_directory(
        train_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    print(f"Found {train_generator.samples} training images")
    print(f"Found {validation_generator.samples} validation images")
    print(f"Classes: {train_generator.class_indices}")
    
    return train_generator, validation_generator

def create_model(num_classes):
    """Create CNN model for image classification"""
    
    model = keras.Sequential([
        # First convolutional block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
        layers.MaxPooling2D(2, 2),
        layers.BatchNormalization(),
        
        # Second convolutional block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.BatchNormalization(),
        
        # Third convolutional block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.BatchNormalization(),
        
        # Fourth convolutional block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.BatchNormalization(),
        
        # Flatten and dense layers
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def save_class_labels(class_indices):
    """Save class labels to file"""
    # Sort classes by index
    sorted_labels = sorted(class_indices.items(), key=lambda x: x[1])
    labels = [label for label, _ in sorted_labels]
    
    with open(labels_save_path, 'w') as f:
        for label in labels:
            f.write(f"{label}\n")
    
    print(f"Class labels saved to {labels_save_path}")
    return labels

def plot_training_history(history):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    # Save plot
    static_dir = os.path.join(base_dir, 'static')
    os.makedirs(static_dir, exist_ok=True)
    plt.savefig(os.path.join(static_dir, 'training_history.png'))
    plt.show()

def main():
    print("TensorFlow version:", tf.__version__)
    print("Keras version:", keras.__version__)
    
    print("\nCreating data generators...")
    train_generator, validation_generator = create_data_generators()
    
    num_classes = len(train_generator.class_indices)
    print(f"\nNumber of classes: {num_classes}")
    
    # Save class labels
    class_labels = save_class_labels(train_generator.class_indices)
    
    print("\nCreating model...")
    model = create_model(num_classes)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Summary:")
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=3, min_lr=0.00001),
        keras.callbacks.ModelCheckpoint(
            model_save_path,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        )
    ]
    
    print("\nStarting training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    print(f"\nModel saved to {model_save_path}")
    
    # Evaluate on validation set
    print("\nEvaluating model on validation set...")
    val_loss, val_accuracy = model.evaluate(validation_generator)
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # Plot training history
    plot_training_history(history)
    
    return model, class_labels

if __name__ == "__main__":
    # Create directories if they don't exist
    os.makedirs(os.path.join(base_dir, 'model'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'static', 'uploads'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'static', 'css'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'static', 'js'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'templates'), exist_ok=True)
    
    # Check if training data exists
    if not os.path.exists(train_dir):
        print(f"ERROR: Training directory {train_dir} does not exist!")
        print("Please create the data/train directory with subfolders for each class")
        print("\nExample structure:")
        print("data/train/")
        print("  ├── book/")
        print("  ├── notebook/")
        print("  ├── pen/")
        print("  ├── bottle/")
        print("  ├── glasses/")
        print("  └── other_objects/")
    else:
        # Check if there are any images
        classes = [d for d in os.listdir(train_dir) 
                  if os.path.isdir(os.path.join(train_dir, d))]
        
        if not classes:
            print("ERROR: No class folders found in data/train/")
            print("Please add at least one class folder with images")
        else:
            print(f"Found classes: {classes}")
            model, labels = main()