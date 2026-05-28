import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_image, class_idx):
        self.model.eval()
        output = self.model(input_image)

        self.model.zero_grad()

        class_loss = output[0, class_idx]
        class_loss.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        cam = cam.cpu().numpy()
        cam = cv2.resize(cam, (224, 224))

        return cam


def overlay_gradcam(original_image, heatmap, alpha=0.4):
    if isinstance(original_image, str):
        original_image = Image.open(original_image).convert('RGB')
    elif isinstance(original_image, Image.Image):
        original_image = original_image.convert('RGB')

    original_image = np.array(original_image)

    if original_image.shape[:2] != (224, 224):
        original_image = cv2.resize(original_image, (224, 224))

    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap),
        cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)

    return Image.fromarray(overlay)


def generate_gradcam_for_image(model, image_path, class_idx, device='cpu'):
    from torchvision import transforms

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0).to(device)

    gradcam = GradCAM(model, target_layer=model.layer4[-1])
    heatmap = gradcam.generate(img_tensor, class_idx)
    result = overlay_gradcam(image_path, heatmap, alpha=0.4)

    return result
