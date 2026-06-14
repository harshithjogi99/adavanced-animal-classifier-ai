import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import gradio as gr

# 1. Clear any hidden background configurations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Build explicit 5-Class Network Architecture
model = models.vgg16(weights=None)
model.classifier[6] = nn.Linear(4096, 5) 
model.load_state_dict(torch.load("animal_vgg16.pth", map_location=device))
model = model.to(device)
model.eval()

# 3. Match image processor requirements
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 4. Self-Contained Prediction Engine
def predict_animal(input_img):
    if input_img is None:
        return "Please upload an image."
    
    # Strictly defined order inside the function to destroy memory leaks!
    strict_labels = ["cats", "dogs", "lion", "panda", "unknown"]
    
    img = Image.fromarray(input_img).convert("RGB")
    tensor_img = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(tensor_img)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    
    # Directly bundle scores to fixed names
    return {strict_labels[i]: float(probabilities[i]) for i in range(5)}

# 5. Interface Creation
demo = gr.Interface(
    fn=predict_animal,
    inputs=gr.Image(),
    outputs=gr.Label(num_top_classes=5),
    title="🦁 Advanced Animal Classifier AI 🐼",
    description="Upload an image to see the absolute math predictions update live.",
    theme="soft"
)

if __name__ == "__main__":
    demo.launch(server_port=7899)
    