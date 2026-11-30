import torch
from transformers import SegformerForSemanticSegmentation

# Translates model to a universal mathematical graph called Open Neural Network Exchange (ONNX)
model = SegformerForSemanticSegmentation.from_pretrained(r"path_to_your_model_directory") # Update this path to your dataset directory
model.eval()
model.cuda()

dummy_input = torch.randn(1, 3, 512, 512, device='cuda')

torch.onnx.export(
    model, 
    dummy_input, 
    "segformer_oil.onnx", 
    opset_version=11, 
    input_names=['input'], 
    output_names=['output']
)
print("ONNX export complete. File saved as: segformer_oil.onnx")
