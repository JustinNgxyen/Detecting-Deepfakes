### Setup
Download dataset from HuggingFace: https://huggingface.co/datasets/yashduhan/DeepFakeDetection
Place the dataset directory alongside the Python scripts.
### Requirements
- Python 3.12 (recommended)
- pip package manager
- CUDA-compatible GPU (recommended but not required)
- Internet connection for downloading pretrained model weights
### Install Dependencies

For the Convolutional Neural Network (CNN):

```bash
pip install torch torchvision numpy pillow scikit-learn
```

For the Vision Transformer (ViT):

```bash
pip install torch torchvision numpy pillow scikit-learn transformers accelerate
```
-Run model files (e.g. python CNN.py)
Both models support CPU and GPU execution. GPU execution
is recommended to reduce training time.

For the Fourier and JPEG:
files can be placed in Google Colab and ran using the steps there.

### Detecting Deepfakes Using Computer Vision Techniques
Deepfakes are an increasingly common occurrence in the wake of advanced artificial intelligence. The ability to quickly generate or alter images using artificial intelligence has made it
difficult to detect and stop. Various computer vision models are used to compare their effectiveness at detecting deepfakes. This includes Convolutional Neural Network, Vision Transformer, Fourier Transform, JPEG Compression Artifact
Detection, Local Binary Pattern, and Generative Adversarial Networks. 
### Please read Final Report for full results

### Contributors
## CNN, VIT: Justin Nguyen
## Fourier, JPEG: Grace Le
## GAN: Eugene Nguyen
