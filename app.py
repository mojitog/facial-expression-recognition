import gradio as gr
import torch
from torchvision import transforms
from PIL import Image

from model import create_model

#from data import num_classes, class_names
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
num_classes = len(class_names)


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = create_model(num_classes=num_classes, freeze_backbone=False)
model = model.to(DEVICE)
model.load_state_dict(torch.load('best_finetuned_model.pth', map_location=DEVICE))
model.eval()

img_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225]),
])

@torch.inference_mode()
def predict(image):
    if image is None:
        return "No image provided."
    
    image = image.convert("RGB")
    image = img_transform(image).unsqueeze(0).to(DEVICE)
    output = model(image)
    #pred = output.argmax(dim=1).item()
    probs = torch.softmax(output, dim=1).squeeze(0)
    #print({cls: float(probs[i]) for i, cls in enumerate(class_names)})
    return {class_names[i]: float(probs[i]) for i in range(len(class_names))}

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Emotion"),
    title="Facial Expression Recognition",
    description="Upload an image to predict the facial expression."
    )
    
if __name__ == "__main__":
    iface.launch()
