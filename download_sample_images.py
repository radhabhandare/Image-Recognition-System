import os
import requests
from pathlib import Path

# Create directories if they don't exist
base_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(base_dir, 'data', 'train')

classes = ['book', 'bottle', 'glasses', 'notebook', 'pen', 'other_objects']

# Sample image URLs (you can add more)
sample_images = {
    'book': [
        'https://images.unsplash.com/photo-1544716278-ca5e3f4abd8c?w=400',
        'https://images.unsplash.com/photo-1495446815901-a7297e633e8d?w=400',
        'https://images.unsplash.com/photo-1524995997946-a1c2e315a42f?w=400'
    ],
    'bottle': [
        'https://images.unsplash.com/photo-1581636625402-29b2a704ef13?w=400',
        'https://images.unsplash.com/photo-1602143407151-7111542de6e8?w=400',
        'https://images.unsplash.com/photo-1569728733287-d3bdb46eccd0?w=400'
    ],
    'glasses': [
        'https://images.unsplash.com/photo-1574258495973-f010dfbb5371?w=400',
        'https://images.unsplash.com/photo-1591076482161-42cec38169a2?w=400',
        'https://images.unsplash.com/photo-1512144429821-43469a410bf3?w=400'
    ],
    'notebook': [
        'https://images.unsplash.com/photo-1531346680769-a1e79e0fb1fc?w=400',
        'https://images.unsplash.com/photo-1541802645635-11f2286a7482?w=400',
        'https://images.unsplash.com/photo-1517842645767-c63904246db8?w=400'
    ],
    'pen': [
        'https://images.unsplash.com/photo-1583485088034-697b5bc54ccd?w=400',
        'https://images.unsplash.com/photo-1626943783945-3651f4e9274b?w=400',
        'https://images.unsplash.com/photo-1626814026160-2237a95fc5a0?w=400'
    ],
    'other_objects': [
        'https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=400',
        'https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=400',
        'https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=400'
    ]
}

def download_image(url, save_path):
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded: {save_path}")
            return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
    return False

# Download images for each class
for class_name in classes:
    class_dir = os.path.join(train_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    
    if class_name in sample_images:
        for i, url in enumerate(sample_images[class_name]):
            file_ext = '.jpg'
            save_path = os.path.join(class_dir, f'{class_name}_{i+1}{file_ext}')
            download_image(url, save_path)

print("\nSample images downloaded!")
print(f"Images saved to: {train_dir}")