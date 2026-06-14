import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# 1. Setup processing hardware
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Rebuild the VGG16 frame to load our custom saved weights
model = models.vgg16(weights=None)
model.classifier[6] = nn.Linear(4096, 5)
model.load_state_dict(torch.load("animal_vgg16.pth", map_location=device))
model = model.to(device)
model.eval()

# Alphabetical class mapping matching your folder layout
class_mapping = ["cat", "dog", "lion", "panda","unknown"]

# 3. Image conversion rules matching standard VGG16 shapes
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def test_single_animal(image_name):
    if not os.path.exists(image_name):
        print(f"❌ Error: Please drop an image named '{image_name}' into your main folder first!")
        return
        
    try:
        img = Image.open(image_name).convert("RGB")
        tensor_img = transform(img).unsqueeze(0).to(device) # Shape conversion to [1, 3, 224, 224]
        
        with torch.no_grad():
            outputs = model(tensor_img)
            _, predicted_idx = torch.max(outputs, 1)
            
        verdict = class_mapping[predicted_idx.item()]
        print(f"\n🔮 AI Prediction: ⭐ This looks like a {verdict.upper()}! ⭐\n")
        
    except Exception as e:
        print(f"❌ Something went wrong reading the image: {e}")

if __name__ == "__main__":
    # Change this name to match whatever test image you download!
    test_single_animal("test_lion2.jpg")