from fastapi import FastAPI, File, UploadFile
import torch
from PIL import Image
import torchvision.transforms as transforms
import io

app = FastAPI()

model = torch.load("model.pth", weights_only=False)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

@app.get("/")
def home():
    return {"message": "API running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        _, predicted = torch.max(output, 1)

    result = "Pneumonia" if predicted.item() == 1 else "Normal"

    return {"result": result}